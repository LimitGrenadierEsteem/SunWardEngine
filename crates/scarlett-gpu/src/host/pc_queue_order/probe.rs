//! Native three-queue ordering regression probe.
use super::*;
pub(crate) fn probe(host: &Host) -> Result<(), String> {
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    const N: u64 = 256;
    let device = &host.device;
    let setup = unsafe {
        (|| -> windows::core::Result<_> {
            let queue = |kind| {
                device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                    Type: kind,
                    ..Default::default()
                })
            };
            let direct = queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let copy = queue(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let compute = queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let marker = Handoff::new(device)?;
            let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok((
                direct,
                copy,
                compute,
                marker,
                copy_fence,
                compute_fence,
                done,
                event,
            ))
        })()
    }
    .map_err(|e| e.to_string())?;
    let (direct, copy, compute, marker, copy_fence, compute_fence, done, event) = setup;
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
    let event = Event(event);
    let src = host.uav_buffer(N).ok_or("native default buffer")?;
    if !device_local_buffer(&src) {
        return Err("probe backing is not device-local".into());
    }
    let first = host.read_back_buffer(N).ok_or("first readback")?;
    let second = host.read_back_buffer(N).ok_or("second readback")?;
    let (a, ap) = host.upload_buffer(N).ok_or("first upload")?;
    let (b, bp) = host.upload_buffer(N).ok_or("second upload")?;
    if ap.is_null() || bp.is_null() {
        return Err("null upload map".into());
    }
    unsafe {
        ap.write_bytes(0x35, N as usize);
        bp.write_bytes(0xa6, N as usize);
    }
    // Compute uses legal buffer-copy commands in this fixture. Actual
    // asynchronous shader dispatch still requires resource/descriptor proof.
    // Separate Execute calls allow buffer state decay to COMMON.
    let record = |kind,
                  dst: &ID3D12Resource,
                  source: &ID3D12Resource|
     -> windows::core::Result<(ID3D12CommandAllocator, ID3D12CommandList)> {
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, kind, &allocator, None)?;
            list.CopyBufferRegion(dst, 0, source, 0, N);
            list.Close()?;
            Ok((allocator, list.cast()?))
        }
    };
    let (_ca, cl) = record(D3D12_COMMAND_LIST_TYPE_COMPUTE, &src, &a).map_err(|e| e.to_string())?;
    let (_xa, xl) =
        record(D3D12_COMMAND_LIST_TYPE_COPY, &first, &src).map_err(|e| e.to_string())?;
    let (_da, dl) = record(D3D12_COMMAND_LIST_TYPE_DIRECT, &src, &b).map_err(|e| e.to_string())?;
    let (_ra, rl) =
        record(D3D12_COMMAND_LIST_TYPE_DIRECT, &second, &src).map_err(|e| e.to_string())?;
    // After any execution, failure is fatal: never destroy live allocations.
    let submitted = unsafe {
        (|| -> windows::core::Result<()> {
            compute.ExecuteCommandLists(&[Some(cl)]);
            compute.Signal(&compute_fence, 1)?;
            {
                let gate = lock_direct();
                direct.Wait(&compute_fence, 1)?;
                assert!(marker.enqueue(&gate, &direct, &copy, &copy_fence, 1, &[Some(dl.clone())]).is_err());
                assert!(marker.enqueue(&gate, &direct, &copy, &copy_fence, 1, &[]).is_err());
                marker.enqueue(&gate, &direct, &copy, &copy_fence, 1, &[Some(xl.clone())])?;
                assert!(marker.enqueue(&gate, &direct, &copy, &copy_fence, 1, &[Some(xl)]).is_err());
                direct.ExecuteCommandLists(&[Some(dl)]);
                direct.ExecuteCommandLists(&[Some(rl)]);
                direct.Signal(&done, 1)?;
            }
            done.SetEventOnCompletion(1, event.0)?;
            Ok(())
        })()
    };
    if let Err(e) = submitted {
        fail(format_args!(
            "PC ordered queue probe submission failed: {e}"
        ));
    }
    if unsafe { WaitForSingleObject(event.0, 15000) } != WAIT_OBJECT_0
        || unsafe { device.GetDeviceRemovedReason() }.is_err()
        || !crate::fence_completion::reached(unsafe { done.GetCompletedValue() }, 1)
        || !crate::fence_completion::reached(unsafe { copy_fence.GetCompletedValue() }, 1)
        || !crate::fence_completion::reached(unsafe { compute_fence.GetCompletedValue() }, 1)
    {
        fail(format_args!("PC ordered queue probe incomplete or removed"));
    }
    let read = |r: &ID3D12Resource, expected: u8| -> Result<(), String> {
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe {
            r.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            if p.is_null() {
                return Err("null readback".into());
            }
            let ok = std::slice::from_raw_parts(p.cast::<u8>(), N as usize)
                .iter()
                .all(|&b| b == expected);
            r.Unmap(0, None);
            if !ok {
                return Err(format!("ordered readback does not contain {expected:#x}"));
            }
        }
        Ok(())
    };
    read(&first, 0x35)?;
    read(&second, 0xa6)?;
    println!(
        "PC_QUEUE_PROBE PASS: COMPUTE -> DIRECT marker -> COPY -> DIRECT; two snapshots, 512 bytes verified, one final CPU wait"
    );
    Ok(())
}
