//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! The scratch buffer is left readable as indirect arguments after a clamp
//! and stays so until the next clamp into it, which moves it straight back
//! to unordered access; it goes back to the common state once, when the
//! list closes. The executions that read it record no barrier of their
//! own, so draws that read records clamped together (`crate::draw`'s
//! windows) follow each other with nothing between them. Before, each
//! execution was followed by a move of the scratch buffer back to the
//! common state, which drivers may treat as a full wait.
//!
//! The executions of one record without a count buffer (all the title's)
//! are clamped in batches ([`batch`], `SCARLETT_INDIRECT_BATCH`): the rest of
//! this is for the others.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex instances, 65,535
//! groups per dimension, in x 2^20 ([`widest`]), and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};

use crate::prep_profile::{Counter as PrepCounter, Scope as PrepScope};

pub(crate) mod batch;
mod pipeline_cache;
pub(crate) use pipeline_cache::prewarm;
use pipeline_cache::{batch_clamp, clamp};

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 1: the records are a
    // window clamped ahead of their draws: one that asks for more than can
    // run is left empty and costs nothing.
    uint has_count;
    uint count_offset;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record of a window, and in memory the CPU maps (where the
// budget was, and is with SCARLETT_INDIRECT_CARD_BUDGET=0) every atomic
// crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    bool ahead = (has_count & 2u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint src_at = args_offset + id.x * stride;
    uint dst_at = id.x * stride;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    if (active && kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = src_args.Load2(src_at);
        if (ahead && (want.x > (1u << 24) || want.y > (1u << 24))) {
            want = uint2(0, 0);
        }
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (scarlett-fork f85101b6, its window checker
        // found 90 of 2^24 vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && kind == 2) {
        uint3 g = src_args.Load3(src_at);
        // Up to WIDEST groups in x run as asked (`widest`).
        g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
        // x * y fits 32 bits where it is looked at; the whole count may not.
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = src_args.Load3(src_at);
        // A record over the most a dispatch runs is a slot the title has
        // not filled (the title leaves all ones there): empty,
        // and not counted below either. (65,535 groups of meshlets read
        // through the garbage beside it read past every buffer.)
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // What the records charge, from `before` on, in lane order: a
        // record that does not fit whole runs empty and takes the rest
        // (`rest`).
        // Only the group's own records are walked (one, clamped alone).
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && kind > 2 && n > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    bool over = fits[gi] == 0;
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint off = 8; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        dst_args.Store3(dst_at, groups);
        for (uint off = 12; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    }
}
"#;

pub(crate) struct Clamp {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE)
}

/// The most groups in x that an indirect dispatch runs as the title asks:
/// 65,535 is the most D3D12 names for a dispatch, 2^20 ([`SOURCE`]'s GROUPS)
/// what is bounded here anyway (`SCARLETT_INDIRECT_WIDE=0`: 65,535; a record
/// that asks for more still runs 65,535).
///
/// The title's tile lists are dispatches of one group per tile, and two of
/// them are classes of the picture's 8x4 tiles, 115,200 in all at
/// 2560x1440: in a captured frame 67,440 and 47,760 (the program
/// 2dc364df5d3278b8 and 940c2635dc1312f4). Cut to 65,535 the first list lost
/// its last 1,905 tiles, the lowest of the picture. The console runs what it
/// is asked (its dispatch counts are 32 bits), and so does an AMD card, whose
/// dispatch packets and group numbers are the same; D3D12 does not look at
/// indirect counts. Other cards stay at 65,535.
fn widest(amd: bool) -> u32 {
    let on = std::env::var_os("SCARLETT_INDIRECT_WIDE").is_none_or(|v| v != "0");
    if amd && on { 1 << 20 } else { 65_535 }
}

/// Whether `device` is an AMD card's.
pub(crate) fn amd(device: &ID3D12Device) -> bool {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
    };
    // SAFETY: plain queries.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| d.VendorId == 0x1002)
    }
}

/// Whether the device is an AMD RDNA 4 card ([`rdna4_id`]).
pub(crate) fn rdna4(device: &ID3D12Device) -> bool {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
    };
    // SAFETY: plain queries.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| rdna4_id(d.VendorId, d.DeviceId))
    }
}

/// AMD's RDNA 4 device ids: 0x7550-0x75ff (Navi 48, Navi 44).
pub(crate) fn rdna4_id(vendor: u32, device: u32) -> bool {
    vendor == 0x1002 && (0x7550..=0x75ff).contains(&device)
}

/// Whether a record that does not fit in what is left of its list's budget
/// takes the rest, so that every record after it runs empty too
/// (`SCARLETT_INDIRECT_REST=1`; off by default so one oversized record takes
/// nothing and later valid draws still run).
fn rest() -> u32 {
    u32::from(std::env::var("SCARLETT_INDIRECT_REST").is_ok_and(|v| v == "1"))
}

/// The clamp compiled from `source` (ours, or in the benchmark the one it
/// replaced).
pub(crate) fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    #[cfg(feature = "diagnostics")]
    let batched = source == batch::SOURCE;
    let source = &format!(
        "#define WIDEST {}u\n#define REST {}\n{source}",
        widest(amd(device)),
        rest()
    );
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        #[cfg(feature = "diagnostics")]
        crate::host::name(&pso, || crate::replay::play::CLAMP.into());
        Ok(Clamp { root, pso })
    }
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
pub(crate) fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    if records.div_ceil(64) > 65535 {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Validate the actual native resource span, not only the guest mirror span.
fn span_fits(width: u64, offset: u64, bytes: u64) -> bool {
    offset.is_multiple_of(4) && offset.checked_add(bytes).is_some_and(|end| end <= width)
}

pub(crate) fn buffer_span_fits(buffer: &ID3D12Resource, offset: u64, bytes: u64) -> bool {
    // SAFETY: a live COM resource is retained by the caller.
    let desc = unsafe { buffer.GetDesc() };
    desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && span_fits(desc.Width, offset, bytes)
}

/// Resolve an indirect range in the exact retained native allocation. The
/// guest address is only a lookup key; no later stage derives a GPU offset
/// from it. Also rejects empty/unaligned ranges before recording any work.
pub(crate) fn source_offset(
    shadow: &crate::shadow::Shadow,
    address: u64,
    bytes: u64,
) -> Option<u64> {
    let span = shadow.native_span(address, bytes)?;
    if !span.gpu.is_multiple_of(4) || !buffer_span_fits(&shadow.buffer, span.offset, span.len) {
        return None;
    }
    Some(span.offset)
}

pub(crate) fn execution_fits(
    buffer: &ID3D12Resource,
    offset: u64,
    spec: (u32, u32, u32),
    count: Option<(&ID3D12Resource, u64)>,
) -> bool {
    let Some(bytes) = validate_layout(spec, offset, count.map(|(_, at)| at)) else {
        return false;
    };
    buffer_span_fits(buffer, offset, bytes)
        && count.is_none_or(|(b, at)| buffer_span_fits(b, at, 4))
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, at offset `0`. The scratch buffer is left in `INDIRECT_ARGUMENT`
/// until the next clamp into it: executions read it with no barrier of
/// their own. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). `None` if the clamp or alignment is not
/// available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let _bound = crate::prep_profile::span(PrepScope::RecordIndirectBound);
    prepare_and_record(list, src, count, spec, false)
}

/// [`bound`] for a window of records clamped ahead of the draws that will
/// read them (`crate::draw`'s windows; no count buffer). The records past
/// the ones the title filled are whatever the buffer holds, and each
/// record clamped charges the list's budget when it is clamped: a slot of
/// all ones, clamped to the most a mesh dispatch runs (65,535 groups),
/// charged a sixteenth of the budget, so sixteen of them emptied every
/// draw of the list after them (run 93: "the largest group count asked for
/// 4294967295", 43 to 153 such records a frame). Here a record that asks
/// for more than can run is left empty and charges nothing; a record
/// clamped alone is clamped and charged as before.
pub(crate) fn bound_ahead(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let _bound = crate::prep_profile::span(PrepScope::RecordIndirectBoundAhead);
    prepare_and_record(list, src, None, spec, true)
}

/// Shared preparation path. Reject bad source spans before allocating GPU
/// scratch or joining clamp compilation.
fn prepare_and_record(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
) -> Option<ID3D12Resource> {
    let profile = crate::prep_profile::counters();
    profile.add(PrepCounter::ClampRequestedRecords, u64::from(spec.2));
    let input = profile.span(PrepScope::IndirectInputResolve);
    let Some(bytes) = validate_layout(spec, src.1, count.map(|(_, off)| off)) else {
        profile.add(PrepCounter::ClampRejectedLayout, 1);
        return None;
    };
    profile.add(PrepCounter::ClampRequestedBytes, bytes);
    if !buffer_span_fits(src.0, src.1, bytes)
        || count.is_some_and(|(b, at)| !buffer_span_fits(b, at, 4))
    {
        profile.add(PrepCounter::ClampRejectedSpan, 1);
        return None;
    }
    drop(input);
    let c = clamp()?;
    let budget = profiled_budget(list)?;
    let dst = list.indirect_scratch(bytes)?;
    clamp_into(list, c, &dst, budget, src, count, spec, ahead, bytes).then_some(dst)
}

fn profiled_budget(list: &HostList) -> Option<u64> {
    let _scope = crate::prep_profile::span(PrepScope::IndirectBudgetAcquire);
    list.budget()
}

/// [`record_clamp_as`] into `list`'s scratch buffer `dst`, from the state
/// the list left it in; afterwards the list knows it is readable as
/// indirect arguments.
#[allow(clippy::too_many_arguments)]
fn clamp_into(
    list: &HostList,
    c: &Clamp,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
    bytes: u64,
) -> bool {
    let before = {
        let _phase = crate::prep_profile::span(PrepScope::IndirectStateLookup);
        list.indirect_state(dst)
    };
    let recorded = record_clamp_validated(
        c,
        &list.list,
        (dst, before),
        budget,
        src,
        count,
        spec,
        ahead,
        bytes,
    );
    if recorded {
        let _phase = crate::prep_profile::span(PrepScope::IndirectStatePublish);
        list.indirect_readable(dst);
    }
    recorded
}

/// Records the clamp into `dst`, which is in state `before` (common, or
/// indirect arguments after an earlier clamp into it), and leaves `dst` in
/// `INDIRECT_ARGUMENT`. `ahead`: the records are a window clamped ahead of
/// their draws ([`bound_ahead`]). False, with nothing recorded, if the
/// layout or the addresses do not fit the clamp.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
) -> bool {
    let profile = crate::prep_profile::counters();
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        profile.add(PrepCounter::ClampRejectedLayout, 1);
        return false;
    };
    if !buffer_span_fits(src, src_offset, bytes)
        || count.is_some_and(|(b, at)| !buffer_span_fits(b, at, 4))
    {
        tracing::warn!(
            kind,
            stride,
            records,
            src_offset,
            bytes,
            "indirect clamp rejected: native resource span out of bounds"
        );
        profile.add(PrepCounter::ClampRejectedSpan, 1);
        return false;
    }
    record_clamp_validated(
        c,
        l,
        (dst, before),
        budget,
        (src, src_offset),
        count,
        (kind, stride, records),
        ahead,
        bytes,
    )
}

/// A GPU VA must name a live nonzero aligned address, and neither its
/// offset nor its end may wrap. Buffer extents are checked separately.
fn native_address_fits(base: u64, offset: u64, bytes: u64) -> bool {
    base != 0
        && base.is_multiple_of(4)
        && offset.is_multiple_of(4)
        && base
            .checked_add(offset)
            .and_then(|at| at.checked_add(bytes))
            .is_some()
}

/// Internal entry: source layout and retained resource spans already checked.
#[allow(clippy::too_many_arguments)]
fn record_clamp_validated(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
    bytes: u64,
) -> bool {
    let profile = crate::prep_profile::counters();
    let _record = profile.span(PrepScope::RecordIndirectClamp);
    let output = profile.span(PrepScope::IndirectOutputValidate);
    if !buffer_span_fits(dst, 0, bytes) {
        profile.add(PrepCounter::ClampRejectedSpan, 1);
        return false;
    }
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if !native_address_fits(src_base, src_offset, bytes)
        || !native_address_fits(dst_gpu, 0, bytes)
        || !native_address_fits(budget, 0, 20)
    {
        profile.add(PrepCounter::ClampRejectedAddress, 1);
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                profile.add(PrepCounter::ClampRejectedAddress, 1);
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !native_address_fits(base, off, 4) {
                profile.add(PrepCounter::ClampRejectedAddress, 1);
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        profile.add(PrepCounter::ClampRejectedAddress, 1);
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [
        kind,
        stride,
        records,
        args_offset,
        has_count | (u32::from(ahead) << 1),
        count_offset,
    ];
    drop(output);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion while `dst`
    // transitions `before -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`. Moving
    // it out of `INDIRECT_ARGUMENT` orders this clamp's writes after every
    // earlier execution's reads of the scratch buffer; nothing else writes it.
    // Diagnostics: counted; `SCARLETT_BARRIER_TEST=indirect` leaves the two
    // waits for every earlier shader write out (the state changes stay).
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    #[cfg(feature = "diagnostics")]
    let waits = crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    let skip = usize::from(!waits);
    unsafe {
        // Earlier shader writes (the title's argument and count passes) first.
        l.ResourceBarrier(&first[skip..]);
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        l.ResourceBarrier(&second[skip..]);
    }
    profile.add(PrepCounter::ClampRecorded, 1);
    profile.add(PrepCounter::ClampRecordedMaxRecords, u64::from(records));
    profile.add(
        PrepCounter::ClampDispatchedGroups,
        u64::from(records.div_ceil(64)),
    );
    true
}

/// Opens a batch in `list` ([`batch`]): a pass that clamps the records of
/// the executions recorded after it, of `source` (a host copy's number and
/// buffer) and of the `recent` ones after it. The table to add them to,
/// and the scratch buffer its places are in. Replaces the list's compute
/// root signature and pipeline (callers bind theirs after). `None` if the
/// clamp is not available.
pub(crate) fn open_batch<'a>(
    list: &HostList,
    source: (u64, &ID3D12Resource),
    recent: impl IntoIterator<Item = &'a (u64, ID3D12Resource)>,
) -> Option<(batch::Table, ID3D12Resource)> {
    use crate::prep_profile::{Counter as PC, Scope as PS};
    let profile = crate::prep_profile::counters();
    let _batch = profile.span(PS::RecordIndirectBatchOpen);
    let gpu = |b: &ID3D12Resource| {
        // SAFETY: a live buffer.
        Some(unsafe { b.GetGPUVirtualAddress() }).filter(|at| at.is_multiple_of(4))
    };
    let Some(first_gpu) = gpu(source.1) else {
        profile.add(PC::BatchOpenBadSource, 1);
        return None;
    };
    let Some(c) = batch_clamp() else {
        profile.add(PC::BatchOpenNoPso, 1);
        return None;
    };
    let Some(budget) = profiled_budget(list) else {
        profile.add(PC::BatchOpenNoBudget, 1);
        return None;
    };
    let Some((jobs, at)) = ({
        let _phase = profile.span(PS::IndirectBatchTableUpload);
        list.scratch(batch::TABLE)
    }) else {
        profile.add(PC::BatchOpenNoUpload, 1);
        return None;
    };
    let Some((dst, base, before)) = list.batch_place() else {
        profile.add(PC::BatchOpenNoScratch, 1);
        return None;
    };
    let mut ids = [0u64; batch::SOURCES];
    let mut sources = [first_gpu; batch::SOURCES];
    ids[0] = source.0;
    {
        let _phase = profile.span(PS::IndirectBatchSourceResolve);
        let others = recent
            .into_iter()
            .filter(|r| r.0 != source.0)
            .take(batch::SOURCES - 1);
        for (i, (id, buffer)) in others.enumerate() {
            if let Some(at) = gpu(buffer) {
                list.keep(buffer);
                (ids[i + 1], sources[i + 1]) = (*id, at);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    {
        let _phase = profile.span(PS::IndirectBatchRecord);
        batch::record(c, &list.list, (&dst, before), budget, sources, jobs);
    }
    profile.add(PC::ClampBatchOpened, 1);
    // SAFETY: the list's own mapped upload memory lives until reset.
    Some((unsafe { batch::Table::new(at, base, ids) }, dst))
}

/// The batched clamp's root signature and pipeline on `device`, for the
/// replayer.
#[cfg(feature = "diagnostics")]
pub(crate) fn batch_for(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    make_from(device, batch::SOURCE).map(|c| (c.root, c.pso))
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

#[cfg(test)]
pub(crate) mod tests;

/// The benchmark of the clamp and its barriers (ignored by default).
#[cfg(test)]
mod bench;

/// What one small draw costs this card, bare and with one thing changed
/// between every two draws: a measurement, not a check (it asserts only
/// that the card answered). The timing run of the lit scene (run 187) has
/// some 11,000 small commands a frame at 5 to 16 microseconds each, and no
/// log says whether that is what we put around a command or what the card
/// takes for one. Each variant here is 10,000 one-triangle draws into a
/// 2560x1440 target, timed on the card by one pair of timestamps around
/// the whole batch (not one per command, which would time the stamps).
///
/// Run by name, no game needed:
/// `cargo test -p scarlett-gpu --release -- --ignored bare_command_cost --nocapture`
#[cfg(test)]
mod bare_cost;

#[cfg(test)]
mod rdna4_tests;

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_indirect_probe() -> Result<(), String> {
    use windows::core::Interface;
    let host = crate::host::made_host().ok_or("no created native device")?;
    let device = &host.device;
    let clamp = make_for(device).map_err(|e| e.to_string())?;
    let worker = make_from(
        device,
        r#"
RWByteAddressBuffer hits : register(u0);
[RootSignature("UAV(u0)")]
[numthreads(1,1,1)]
void main() { uint old; hits.InterlockedAdd(0,1,old); }
"#,
    )
    .map_err(|e| e.to_string())?;
    let (args, ap) = host.upload_buffer(256).ok_or("indirect source")?;
    let (count, cp) = host.upload_buffer(256).ok_or("indirect count")?;
    let (budget, bp) = host.shared_buffer(256).ok_or("indirect budget")?;
    let (hits, hp) = host.shared_buffer(256).ok_or("indirect hit counter")?;
    let bounded = host.uav_buffer(256).ok_or("indirect native scratch")?;
    if [ap, cp, bp, hp].iter().any(|p| p.is_null()) {
        return Err("unmapped indirect fixture".into());
    }
    let mut input = [0u8; 256];
    let mut counter = [0u8; 256];
    for (i, v) in [3u32, 1, 1, 7, 1, 1].iter().enumerate() {
        input[32 + i * 4..36 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    counter[20..24].copy_from_slice(&1u32.to_le_bytes());
    unsafe {
        std::ptr::copy_nonoverlapping(input.as_ptr(), ap, 256);
        std::ptr::copy_nonoverlapping(counter.as_ptr(), cp, 256);
        bp.write_bytes(0, 256);
        hp.write_bytes(0, 256);
    }
    let spec = (2, 12, 2);
    if !execution_fits(&args, 32, spec, Some((&count, 20)))
        || execution_fits(&args, 240, spec, Some((&count, 20)))
        || execution_fits(&args, 32, spec, Some((&count, 254)))
        || execution_fits(&args, 34, spec, Some((&count, 20)))
    {
        return Err("native indirect span regression".into());
    }
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            ..Default::default()
        })
    }
    .map_err(|e| e.to_string())?;
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, kind, &allocator, None) }
            .map_err(|e| e.to_string())?;
    let fence: ID3D12Fence =
        unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: 12,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature = None;
    unsafe { device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut signature) }
        .map_err(|e| e.to_string())?;
    let signature: ID3D12CommandSignature = signature.ok_or("indirect native signature")?;
    let bytes = validate_layout(spec, 32, Some(20)).ok_or("indirect layout")?;
    if !record_clamp_validated(
        &clamp,
        &list,
        (&bounded, D3D12_RESOURCE_STATE_COMMON),
        unsafe { budget.GetGPUVirtualAddress() },
        (&args, 32),
        Some((&count, 20)),
        spec,
        false,
        bytes,
    ) {
        return Err("native indirect clamp".into());
    }
    unsafe {
        list.SetComputeRootSignature(&worker.root);
        list.SetPipelineState(&worker.pso);
        list.SetComputeRootUnorderedAccessView(0, hits.GetGPUVirtualAddress());
        list.ExecuteIndirect(&signature, 2, &bounded, 0, Some(&count), 20);
        list.Close().map_err(|e| e.to_string())?;
        let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
        queue.ExecuteCommandLists(&[Some(command)]);
        if queue.Signal(&fence, 1).is_err() {
            std::process::abort();
        }
    }
    let began = std::time::Instant::now();
    loop {
        let v = unsafe { fence.GetCompletedValue() };
        if v == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        if v >= 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())?;
    let (observed, charged) = unsafe {
        (
            hp.cast::<u32>().read_volatile(),
            bp.cast::<u32>().read_volatile(),
        )
    };
    let untouched = unsafe {
        std::slice::from_raw_parts(ap, 256) == input
            && std::slice::from_raw_parts(cp, 256) == counter
    };
    if observed != 3 || charged != 192 || !untouched {
        return Err(format!(
            "native indirect result: hits={observed}, budget={charged}, source_unchanged={untouched}"
        ));
    }
    println!(
        "PC_NATIVE_INDIRECT_PROBE PASS: nonzero args/count offsets, 3 groups, budget=192, sources unchanged"
    );
    Ok(())
}
