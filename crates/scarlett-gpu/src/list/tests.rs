use super::*;
use crate::object::slot;

#[test]
#[cfg(windows)]
fn native_recording_requires_open_host_list() {
    assert!(crate::host::host().is_some(), "D3D12 device required");
    let null = std::ptr::null();
    let mut allocator = null;
    assert_eq!(
        create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let mut list = null;
    assert_eq!(
        object::hand_out(
            LIST,
            boxed(0, null, false),
            &LIST_IIDS[1],
            &LIST_IIDS,
            &mut list
        ),
        S_OK
    );
    let host = host_list(list).unwrap();
    assert!(host.native_recording_open());
    // SAFETY: this test holds the only guest reference and records serially.
    assert_eq!(
        unsafe { with_native_recording(list as usize, &[], |_| 17) },
        Some(17)
    );
    assert!(!host.untouched());
    assert_eq!(close(list), S_OK);
    assert_eq!(
        unsafe { with_native_recording(list as usize, &[], |_| 23) },
        None
    );
    assert_eq!(reset(list, allocator, null), S_OK);
    assert_eq!(
        unsafe { with_native_recording(list as usize, &[], |_| 29) },
        Some(29)
    );
    assert_eq!(unsafe { with_native_recording(0, &[], |_| 31) }, None);
    assert_eq!(close(list), S_OK);
    assert_eq!(list_release(list), 0);
    assert_eq!(allocator_release(allocator), 0);
    eprintln!("VALIDATED native_recording_requires_open_host_list");
}

#[test]
fn barrier_batch_dedup_preserves_dependency_boundaries() {
    let a = Barrier {
        first: 1usize as This,
        ..UAV_BARRIER
    };
    let b = Barrier {
        first: 2usize as This,
        ..UAV_BARRIER
    };
    let transition = Barrier { kind: 0, ..a };
    let alias = Barrier { kind: 1, ..a };
    let mut batch = vec![
        a,
        a,
        b,
        a,
        transition,
        a,
        a,
        alias,
        a,
        UAV_BARRIER,
        UAV_BARRIER,
    ];
    assert_eq!(dedup_uav_batch(&mut batch), 3);
    assert_eq!(
        batch
            .iter()
            .map(|b| (b.kind, b.first as usize))
            .collect::<Vec<_>>(),
        vec![
            (2, 1),
            (2, 2),
            (2, 1),
            (0, 1),
            (2, 1),
            (1, 1),
            (2, 1),
            (2, 0)
        ]
    );
}

#[test]
fn barrier_batch_dedup_preserves_flags_and_empty_batches() {
    let marked = Barrier {
        flags: 1,
        ..UAV_BARRIER
    };
    let mut batch = vec![marked, marked, UAV_BARRIER, marked];
    assert_eq!(dedup_uav_batch(&mut batch), 0);
    assert_eq!(batch.len(), 4);
    assert_eq!(dedup_uav_batch(&mut Vec::new()), 0);
}

#[test]
fn idle_lists_kept_short_under_memory_pressure() {
    assert_eq!(idle_most_for(false), IDLE_MOST.0);
    assert_eq!(idle_most_for(true), IDLE_TIGHT);
    assert!(IDLE_TIGHT < IDLE_MOST.0);
}

#[test]
fn every_inline_command_falls_back_to_the_table() {
    let null = std::ptr::null();
    let mut allocator = null;
    assert_eq!(
        create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let mut list = null;
    let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
    assert_eq!(hr, S_OK);
    // What the title's inline draw checks: put < draw limit.
    // SAFETY: the list is 0x560 bytes.
    let (put, draw_limit, api_limit) = unsafe {
        let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
        (at(0x18), at(0x28), at(0x30))
    };
    assert!(put >= draw_limit && put >= api_limit);
    // The console's ID3D12GraphicsCommandList6, as the title asks.
    let mut same = null;
    assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
    assert_eq!(same, list);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
    assert_eq!(
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
        S_OK
    );
    // List-owned upload memory: aligned, writable, gone at reset.
    let p = allocate_upload(list, 40, 0x100);
    assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
    // SAFETY: 40 bytes were handed out.
    unsafe { p.write_bytes(0xab, 40) };
    assert!(
        allocate_upload(list, 8, 0x30).is_null(),
        "not a power of two"
    );
    assert_eq!(reset(list, allocator, null), S_OK);
    // SAFETY: the list is ours.
    assert!(
        unsafe { &(*list.cast::<List>()).uploads }
            .lock()
            .unwrap()
            .is_empty()
    );
    let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
    assert_eq!(release(list), 0);
    assert_eq!(release(allocator), 0);
}

/// An offset near `u64::MAX` must not overflow and write outside the
/// query destination buffer.
#[test]
fn resolve_queries_rejects_overflowing_offset() {
    let null = std::ptr::null();
    let mut allocator = null;
    assert_eq!(
        create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
        S_OK
    );
    let mut list = null;
    assert_eq!(
        create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
        S_OK
    );
    let buffer = crate::resource::test_buffer(64);
    // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
    resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
    let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
    for object in [buffer, list, allocator] {
        assert_eq!(release(object), 0);
    }
}
