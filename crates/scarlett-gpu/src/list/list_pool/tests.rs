use super::*;
use windows::core::Interface;

/// Exercise the native reset/admission path with a real, covering fence.
/// The discarded recording is deliberately not in the executed set.
#[test]
#[ignore = "fresh native D3D12 process: completed list recycling"]
fn native_completed_lists_recycle_in_order_and_discarded_list_is_excluded() {
    let _turn = crate::indirect::tests::warp_turn();
    let host = crate::host::host().expect("native D3D12 device");
    assert!(pools());
    assert_eq!(idle_lists(), 0);
    const COUNT: usize = 11;
    const STRIDE: usize = 64;
    let (src, up) = host.upload_buffer((COUNT * STRIDE) as u64).expect("upload");
    let (dst, out) = host
        .shared_buffer((COUNT * STRIDE) as u64)
        .expect("readback");
    unsafe {
        std::ptr::write_bytes(out, 0, COUNT * STRIDE);
    }
    let mut detached = Vec::new();
    let mut identities = Vec::new();
    let mut epochs = Vec::new();
    let mut ran = Vec::new();
    for i in 0..COUNT {
        let at = i * STRIDE;
        let value = (0x31 + i) as u8;
        unsafe {
            std::ptr::write_bytes(up.add(at), value, STRIDE);
        }
        let list = host.new_list().expect("list");
        let identity = list.list.as_raw() as usize;
        assert!(!identities.contains(&identity));
        list.keep(&src);
        list.keep(&dst);
        unsafe {
            list.list
                .CopyBufferRegion(&dst, at as u64, &src, at as u64, STRIDE as u64);
        }
        list.close();
        identities.push(identity);
        epochs.push(list.recording_id());
        if i != 4 {
            host.execute_sync_internal(&list);
            ran.push(i);
        }
        let bytes = unsafe { std::slice::from_raw_parts(out.add(at), STRIDE) };
        assert!(bytes.iter().all(|&b| b == if i == 4 { 0 } else { value }));
        detached.push(Detached {
            host: list,
            _uploads: Vec::new(),
            _state: Default::default(),
        });
    }
    unsafe { host.device.GetDeviceRemovedReason() }.expect("device alive");
    recycle(detached, &ran);
    assert_eq!(idle_lists(), ran.len());
    let mut reused = Vec::new();
    for i in ran.into_iter().rev() {
        let list = fresh_list().expect("completed pool owner");
        assert_eq!(list.list.as_raw() as usize, identities[i]);
        assert_ne!(list.recording_id(), epochs[i]);
        assert!(list.native_recording_open());
        list.close();
        reused.push(list);
    }
    assert_eq!(idle_lists(), 0);
    drop(reused);
    println!(
        "LIST_POOL_PASS completed_reused=10 discarded_excluded=true lifo=true reset_epochs=true readback_exact=true"
    );
}
