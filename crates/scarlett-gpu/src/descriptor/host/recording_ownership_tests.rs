use super::*;
#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_heap_slot_owners_survive_recording_reset() {
    let host = crate::host::host().expect("native host required");
    let heap = std::sync::Arc::new(HostHeap::new(false, 4).expect("native view heap"));
    let mut texture: Option<ID3D12Resource> = None;
    // A real writable native texture and a real SRV in the heap.
    unsafe {
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 4,
                    Height: 4,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            )
            .unwrap();
    }
    let texture = texture.unwrap();
    unsafe {
        host.device
            .CreateShaderResourceView(&texture, None, heap.cpu(0).unwrap());
    }
    heap.keep(0, Some(texture.clone()));
    let native = windows::core::Interface::as_raw(&texture) as usize;
    drop(texture);
    let list = host.new_list().unwrap();
    list.keep_descriptor_heap(&heap);
    list.keep_descriptor_heap(&heap);
    assert_eq!(
        std::sync::Arc::strong_count(&heap),
        2,
        "dedup by heap identity"
    );
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
    }
    let weak = std::sync::Arc::downgrade(&heap);
    drop(heap);
    list.close();
    // Keep ownership through a real submission and its fence.
    host.execute_sync_internal(&list);
    let held = weak.upgrade().expect("recorded heap must survive");
    assert_eq!(
        held.kept_in(0)
            .map(|r| windows::core::Interface::as_raw(&r) as usize),
        Some(native)
    );
    drop(held);
    list.reset();
    assert!(
        weak.upgrade().is_none(),
        "reset releases the recording's heap owner"
    );
    eprintln!("RT_ALIAS_HOST_HEAP_OWNER_PASS: native slot retained until recording reset");
}
