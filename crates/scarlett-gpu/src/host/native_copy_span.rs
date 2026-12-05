//! Validate native copy operands independently of guest CPU addresses.
use super::*;

pub(super) fn range_fits(width: u64, offset: u64, bytes: u64) -> bool {
    bytes != 0 && offset.checked_add(bytes).is_some_and(|end| end <= width)
}
pub(super) fn fits(resource: &ID3D12Resource, offset: u64, bytes: u64) -> bool {
    let desc = unsafe { resource.GetDesc() };
    desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && range_fits(desc.Width, offset, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_end_allowed_and_empty_ranges_rejected() {
        assert!(range_fits(1024, 1000, 24));
        assert!(range_fits(1024, 0, 1024));
        assert!(!range_fits(1024, 1000, 25));
        assert!(!range_fits(1024, 1024, 0));
    }
    #[test]
    fn native_range_does_not_wrap() {
        assert!(!range_fits(u64::MAX, u64::MAX - 3, 4));
        assert!(range_fits(u64::MAX, u64::MAX - 3, 3));
        assert!(!range_fits(256, 257, 1));
    }
}

/// Record one independent copy between two separately owned committed
/// DEFAULT buffers. The caller must establish that neither is placed or
/// aliases another resource and that both enter in COMMON. The copy
/// returns both resources to COMMON just like the staged prelude.
/// False records nothing; compound and uncertain operations stay staged.
pub(super) fn record_direct(
    list: &ID3D12GraphicsCommandList,
    source: &ID3D12Resource,
    source_offset: u64,
    dest: &ID3D12Resource,
    dest_offset: u64,
    bytes: u64,
) -> bool {
    let Some(plan) = prepare_direct(source, source_offset, dest, dest_offset, bytes) else {
        return false;
    };
    plan.record(list);
    true
}

#[derive(Clone, Copy)]
pub(super) struct DirectCopy<'a> {
    source: &'a ID3D12Resource,
    source_offset: u64,
    dest: &'a ID3D12Resource,
    dest_offset: u64,
    bytes: u64,
}
pub(super) fn prepare_direct<'a>(
    source: &'a ID3D12Resource,
    source_offset: u64,
    dest: &'a ID3D12Resource,
    dest_offset: u64,
    bytes: u64,
) -> Option<DirectCopy<'a>> {
    if source.as_raw() == dest.as_raw()
        || !fits(source, source_offset, bytes)
        || !fits(dest, dest_offset, bytes)
        || !super::pc_queue_order::device_local_buffer(source)
        || !super::pc_queue_order::device_local_buffer(dest)
    {
        return None;
    }
    Some(DirectCopy {
        source,
        source_offset,
        dest,
        dest_offset,
        bytes,
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyRange {
    level: u32,
    source: usize,
    dest: usize,
    from: u64,
    to: u64,
    bytes: u64,
}

fn batch_safe(ranges: &[CopyRange]) -> bool {
    use std::collections::{BTreeMap, BTreeSet};
    if ranges.is_empty() {
        return false;
    }
    let mut reads = BTreeSet::new();
    let mut writes: BTreeMap<(u32, usize), Vec<(u64, u64)>> = BTreeMap::new();
    for r in ranges {
        if r.source == r.dest || r.bytes == 0 || r.from.checked_add(r.bytes).is_none() {
            return false;
        }
        let Some(end) = r.to.checked_add(r.bytes) else {
            return false;
        };
        reads.insert((r.level, r.source));
        writes
            .entry((r.level, r.dest))
            .or_default()
            .push((r.to, end));
    }
    for (key, spans) in &mut writes {
        if reads.contains(key) {
            return false;
        }
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return false;
        }
    }
    true
}

pub(super) fn prepare_batch<'a>(
    mut copies: Vec<(u32, DirectCopy<'a>)>,
) -> Option<Vec<DirectCopy<'a>>> {
    let ranges: Vec<_> = copies
        .iter()
        .map(|(level, r)| CopyRange {
            level: *level,
            source: r.source.as_raw() as usize,
            dest: r.dest.as_raw() as usize,
            from: r.source_offset,
            to: r.dest_offset,
            bytes: r.bytes,
        })
        .collect();
    if !batch_safe(&ranges) {
        return None;
    }
    copies.sort_by_key(|(level, _)| *level);
    Some(copies.into_iter().map(|(_, r)| r).collect())
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    fn r(level: u32, source: usize, dest: usize, to: u64, bytes: u64) -> CopyRange {
        CopyRange {
            level,
            source,
            dest,
            from: 0,
            to,
            bytes,
        }
    }
    #[test]
    fn independent_and_ordered_native_copies() {
        assert!(batch_safe(&[
            r(0, 1, 2, 0, 16),
            r(0, 1, 2, 16, 16),
            r(1, 2, 3, 0, 32)
        ]));
        assert!(batch_safe(&[r(0, 1, 2, 0, 16), r(1, 2, 1, 0, 16)]));
    }
    #[test]
    fn aliases_conflicts_and_invalid_ranges_stay_staged() {
        assert!(!batch_safe(&[r(0, 1, 2, 0, 16), r(0, 2, 3, 0, 16)]));
        assert!(!batch_safe(&[r(0, 1, 2, 0, 16), r(0, 3, 2, 15, 16)]));
        assert!(!batch_safe(&[r(0, 1, 1, 0, 16)]));
        assert!(!batch_safe(&[r(0, 1, 2, u64::MAX, 1)]));
        assert!(!batch_safe(&[r(0, 1, 2, 0, 0)]));
        assert!(!batch_safe(&[]));
    }
}

impl DirectCopy<'_> {
    pub(super) fn record(self, list: &ID3D12GraphicsCommandList) {
        let Self {
            source,
            source_offset,
            dest,
            dest_offset,
            bytes,
        } = self;
        // SAFETY: the recorder supplies separate live committed buffers, a
        // checked range on each, and a covering DIRECT command-list owner.
        unsafe {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
            list.CopyBufferRegion(dest, dest_offset, source, source_offset, bytes);
            list.ResourceBarrier(&[
                transition(
                    source,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    dest,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_native_copy_probe() -> Result<(), String> {
    let host = crate::host::made_host().ok_or("no created native device")?;
    let device = &host.device;
    const N: u64 = 4096;
    let a = host.uav_buffer(N).ok_or("native source buffer")?;
    let b = host.uav_buffer(N).ok_or("native destination buffer")?;
    let (up, ptr) = host.upload_buffer(N * 2).ok_or("native upload")?;
    let out = host.read_back_buffer(N * 2).ok_or("native copy readback")?;
    if ptr.is_null() {
        return Err("native upload mapping".into());
    }
    let original: Vec<u8> = (0..N)
        .map(|i| (i.wrapping_mul(13) ^ (i >> 3)) as u8)
        .collect();
    unsafe {
        std::ptr::copy_nonoverlapping(original.as_ptr(), ptr, N as usize);
        ptr.add(N as usize).write_bytes(0xb7, N as usize);
    }
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            ..Default::default()
        })
    }
    .map_err(|e| e.to_string())?;
    let alloc: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, kind, &alloc, None) }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence =
        unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    unsafe {
        list.CopyBufferRegion(&a, 0, &up, 0, N);
        list.CopyBufferRegion(&b, 0, &up, N, N);
        list.ResourceBarrier(&[
            transition(
                &a,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            transition(
                &b,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ]);
    }
    if record_direct(&list, &a, 0, &a, 64, 16)
        || record_direct(&list, &a, N - 2, &b, 0, 4)
        || record_direct(&list, &a, 0, &b, N, 1)
        || record_direct(&list, &a, 0, &b, 0, 0)
    {
        return Err("invalid or same-resource native copy was recorded".into());
    }
    if !record_direct(&list, &a, 37, &b, 101, 113) {
        return Err("valid independent native copy rejected".into());
    }
    unsafe {
        list.CopyBufferRegion(&out, 0, &a, 0, N);
        list.CopyBufferRegion(&out, N, &b, 0, N);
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
    let mut expected = vec![0xb7; N as usize];
    expected[101..214].copy_from_slice(&original[37..150]);
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let matches = unsafe {
        out.Map(0, None, Some(&mut ptr))
            .map_err(|e| e.to_string())?;
        if ptr.is_null() {
            return Err("native copy readback mapping".into());
        }
        let read = std::slice::from_raw_parts(ptr.cast::<u8>(), N as usize * 2);
        let same = read[..N as usize] == original && read[N as usize..] == expected;
        out.Unmap(0, None);
        same
    };
    if !matches {
        return Err("direct copy changed source or bytes outside destination range".into());
    }
    println!(
        "PC_NATIVE_DIRECT_COPY_PROBE PASS: 113 bytes, exact readback, preserved surrounding bytes, rejected same-resource and invalid ranges"
    );
    Ok(())
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_native_copy_batch_probe() -> Result<(), String> {
    let host = crate::host::made_host().ok_or("native device")?;
    let device = &host.device;
    const N: u64 = 4096;
    let a = host.uav_buffer(N).ok_or("source")?;
    let b = host.uav_buffer(N).ok_or("middle")?;
    let c = host.uav_buffer(N).ok_or("destination")?;
    let (up, ptr) = host.upload_buffer(N * 3).ok_or("upload")?;
    let out = host.read_back_buffer(N * 3).ok_or("readback")?;
    let mut expected = Vec::with_capacity(N as usize * 3);
    expected.extend((0..N).map(|i| (i.wrapping_mul(17) ^ (i >> 3)) as u8));
    expected.resize(2 * N as usize, 0xb7);
    expected.resize(3 * N as usize, 0xd3);
    if ptr.is_null() {
        return Err("upload mapping".into());
    }
    unsafe {
        std::ptr::copy_nonoverlapping(expected.as_ptr(), ptr, expected.len());
    }
    let first = prepare_direct(&a, 37, &b, 101, 113).ok_or("first copy")?;
    let second = prepare_direct(&a, 150, &c, 333, 31).ok_or("second copy")?;
    let third = prepare_direct(&b, 101, &c, 512, 113).ok_or("dependent copy")?;
    let overlap = prepare_direct(&a, 42, &b, 110, 16).ok_or("overlap fixture")?;
    if prepare_batch(vec![(0, first), (0, third)]).is_some()
        || prepare_batch(vec![(0, first), (0, overlap)]).is_some()
    {
        return Err("native batch conflict accepted".into());
    }
    // Supply the dependent operation first to exercise stable level ordering.
    let plan =
        prepare_batch(vec![(1, third), (0, first), (0, second)]).ok_or("native batch plan")?;
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            ..Default::default()
        })
    }
    .map_err(|e| e.to_string())?;
    let alloc: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, kind, &alloc, None) }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence =
        unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    let buffers = [&a, &b, &c];
    unsafe {
        for (i, r) in buffers.iter().enumerate() {
            list.CopyBufferRegion(*r, 0, &up, i as u64 * N, N);
        }
        let barriers: Vec<_> = buffers
            .iter()
            .map(|r| {
                transition(
                    r,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COMMON,
                )
            })
            .collect();
        list.ResourceBarrier(&barriers);
    }
    for copy in plan {
        copy.record(&list);
    }
    unsafe {
        for (i, r) in buffers.iter().enumerate() {
            list.CopyBufferRegion(&out, i as u64 * N, *r, 0, N);
        }
        list.Close().map_err(|e| e.to_string())?;
        let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
        queue.ExecuteCommandLists(&[Some(command)]);
        if queue.Signal(&fence, 1).is_err() {
            std::process::abort();
        }
    }
    let started = std::time::Instant::now();
    loop {
        let v = unsafe { fence.GetCompletedValue() };
        if v == u64::MAX || started.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        if v >= 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())?;
    let n = N as usize;
    expected.copy_within(37..150, n + 101);
    expected.copy_within(150..181, 2 * n + 333);
    expected.copy_within(n + 101..n + 214, 2 * n + 512);
    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
    let same = unsafe {
        out.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        if p.is_null() {
            return Err("readback mapping".into());
        }
        let same = std::slice::from_raw_parts(p.cast::<u8>(), expected.len()) == expected;
        out.Unmap(0, None);
        same
    };
    if !same {
        return Err("native compound copy data mismatch".into());
    }
    println!(
        "PC_NATIVE_COPY_BATCH_PROBE PASS: 3 native transfers, 2 ordered levels, 257 bytes, exact full readback, overlap and same-level aliases rejected"
    );
    Ok(())
}
