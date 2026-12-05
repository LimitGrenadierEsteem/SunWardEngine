//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`SCARLETT_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `SCARLETT_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;
mod layout;
mod pool;
mod recording;
use pool::memory;
pub(super) use pool::{Memory, give_back};

pub(super) fn own() -> bool {
    if crate::resource::pc_native_profile::unified_memory() == Some(false) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`SCARLETT_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("SCARLETT_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(
            SCATTER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "scarlett: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}
impl Own {
    pub(in crate::host) fn buffer(&self)->&ID3D12Resource { &self.memory.buffer }
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(
    host: &Host,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let layout::Layout {
        copies,
        pairs,
        bytes,
    } = layout::build(dirty.iter().map(|(_, r)| r.as_slice()))?;
    if bytes == 0 {
        return None;
    }
    let mut memory = memory(host, bytes)?;
    let (fill, mapped) = memory.begin_fill(bytes);
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut private_bytes = 0u64;
    let mut private_runs = 0u64;
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        if shadow.is_private_upload() {
            for &(a, to, n) in &copy.runs {
                // SAFETY: this is a disjoint span of the owned upload.
                let dst = unsafe { std::slice::from_raw_parts_mut((mapped + to as usize) as *mut u8, n) };
                shadow.private_upload_bytes(a, dst)?;
                private_bytes += n as u64;
                private_runs += 1;
            }
        } else {
            moves.extend(
                copy.runs.iter()
                    .map(|&(a, to, n)| (shadow.card_data(a, n) as usize, mapped + to as usize, n)),
            );
        }
    }
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let one = |i: usize| {
        let task = &pairs[i];
        let shadow = &dirty[task.which].0;
        let ranges = task.ranges;
        let mut to = (mapped + task.offset as usize) as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            let from = if shadow.is_private_upload() { None } else { Some(shadow.card_data(a, b - a)) };
            for offset in (a..b).step_by(4) {
                let word = if let Some(from) = from {
                    // SAFETY: committed reference bytes for this range.
                    unsafe { from.add(offset - a).cast::<u32>().read_unaligned() }
                } else {
                    shadow.private_upload_word(offset).unwrap_or_else(|| {
                        fail(format_args!("missing captured private upload word at {offset}"))
                    })
                };
                // SAFETY: this task owns its disjoint scatter span.
                unsafe {
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    match pairs.len() {
        0 => {}
        1 => one(0),
        n => crate::land::each_under(n, &one),
    }
    STATS[0].fetch_add(private_bytes + moves.iter().map(|m| m.2 as u64).sum::<u64>(), Ordering::Relaxed);
    STATS[1].fetch_add(private_runs + moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(
        copies.iter().map(|c| u64::from(c.pairs.1)).sum(),
        Ordering::Relaxed,
    );
    crate::shadow::copy_all(moves);
    memory.finish_fill(fill);
    for (shadow, ranges) in dirty {
        if shadow.is_private_upload() && !ranges.is_empty() {
            shadow.finish_private_upload();
        }
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies })
}

impl Own {
    pub(in crate::host) fn reserve_gpu(&mut self, fence: &ID3D12Fence, value: u64) {
        self.memory.reserve_gpu(fence, value);
    }
    /// Keep the memory until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

/// Exercise the production bulk and scatter upload paths against the
/// actual local directory owner, including a write after capture.
#[cfg(feature = "diagnostics")]
pub(crate) fn pc_directory_upload_probe() -> Result<(), String> {
    use windows::core::Interface;
    if crate::resource::pc_native_profile::unified_memory() != Some(false) {
        return Ok(());
    }
    let host = host().ok_or("directory probe host")?;
    const BYTES: u64 = 64 << 10;
    let directory = crate::shadow::native_directory(BYTES).ok_or("private directory")?;
    if !directory.is_directory() || directory.card_sides().is_none_or(|(s, h, _)| s.is_some() || h.is_some()) {
        return Err("directory retained a staging or hash backing".into());
    }
    let device = &host.device;
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
    }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    let readback = host.read_back_buffer(BYTES).ok_or("directory readback")?;
    let submit = |number: u64, ranges: Vec<(usize, usize)>, state, expected: [(usize, [u32; 2]); 2]| -> Result<(), String> {
        let dirty = [(directory.clone(), ranges)];
        let mut owned = take(host, &dirty).ok_or("directory owned upload")?;
        let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, kind, &allocator, None) }.map_err(|e| e.to_string())?;
        owned.reserve_gpu(&fence, number);
        unsafe {
            owned.record(host, &list, &dirty, |_| false);
            list.ResourceBarrier(&[transition(&directory.buffer, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&readback, 0, &directory.buffer, 0, BYTES);
            list.Close().map_err(|e| e.to_string())?;
            let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(command)]);
            if queue.Signal(&fence, number).is_err() { std::process::abort(); }
        }
        let began = std::time::Instant::now();
        loop {
            let value = unsafe { fence.GetCompletedValue() };
            if value == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) { std::process::abort(); }
            if value >= number { break; }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())?;
        let mut data = std::ptr::null_mut();
        let correct = unsafe {
            readback.Map(0, None, Some(&mut data)).map_err(|e| e.to_string())?;
            if data.is_null() { return Err("directory readback mapping".into()); }
            let words = std::slice::from_raw_parts(data.cast::<u32>(), BYTES as usize / 4);
            let correct = words.chunks_exact(2).enumerate().all(|(i, v)| {
                let wanted = expected.iter().find(|e| e.0 == i).map_or([0; 2], |e| e.1);
                v == wanted
            });
            readback.Unmap(0, None);
            correct
        };
        if !correct { return Err(format!("directory transfer {number} changed unexpected bytes")); }
        give_back(host, owned.memory());
        Ok(())
    };
    directory.directory_set(3, [1, 0x10000]).ok_or("entry 3")?;
    directory.directory_set(17, [2, 0x20000]).ok_or("entry 17")?;
    directory.capture_private_upload();
    // This write is newer than the upload being prepared.
    directory.directory_set(3, [4, 0x40000]).ok_or("later entry")?;
    let ranges = directory.drain_private_upload_probe();
    if ranges != [(0, BYTES as usize)] { return Err("directory initial transfer extent".into()); }
    submit(1, ranges, D3D12_RESOURCE_STATE_COPY_DEST, [(3, [1, 0x10000]), (17, [2, 0x20000])])?;
    directory.directory_set(17, [0; 2]).ok_or("clear entry")?;
    directory.capture_private_upload();
    let ranges = directory.drain_private_upload_probe();
    if ranges != [(24, 32), (136, 144)] { return Err("directory delta transfer extent".into()); }
    submit(2, ranges, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, [(3, [4, 0x40000]), (17, [0; 2])])?;
    directory.capture_private_upload();
    if !directory.drain_private_upload_probe().is_empty() {
        return Err("directory resubmitted clean entries".into());
    }
    println!("PC_DIRECTORY_DELTA_PROBE PASS: local owner, no CPU snapshot, 64 KiB initial upload, 16-byte delta, GPU readback");
    Ok(())
}
