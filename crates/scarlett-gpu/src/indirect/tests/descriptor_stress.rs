use super::*;

/// What raw loads through views that are not raw give past the view's
/// end (ignored: a measurement of the card). A buffer view of 4 KiB in a
/// buffer of 1 MiB whose every dword says where it lies: zeros past the
/// view, or the bytes there (whatever the card has in that place).
#[test]
#[ignore]
fn raw_loads_past_views() {
    let Some(mut gpu) = WarpHarness::on(std::env::var_os("SCARLETT_BENCH_WARP").is_some()) else {
        return;
    };
    const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4,b0), DescriptorTable(SRV(t0,numDescriptors=8)), UAV(u0), DescriptorTable(CBV(b1,numDescriptors=8))"
cbuffer C : register(b0) { uint which; uint first; uint step; uint at; }
ByteAddressBuffer v[8] : register(t0);
struct Block { uint4 d[4096]; };
ConstantBuffer<Block> c[8] : register(b1);
RWByteAddressBuffer o : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint g : SV_GroupIndex) {
    if (step == 0) { if (id.x == 0) o.Store(at, v[which].Load(first)); }
    else if (step == 1) { if (id.x == 0) o.Store(at, c[which].d[first / 16][(first / 4) & 3]); }
    else if (step == 16) { o.Store(at + id.x * 4, c[which].d[first / 16 + id.x][(first / 4) & 3]); }
    else { o.Store(at + id.x * 4, v[which].Load(first + id.x * step)); }
}
"#;
    let pass = compile_cs(&gpu.device, SOURCE).expect("the pass must compile");
    let (buffer, data, _) = gpu.shared_buffer(1 << 20);
    for i in 0..(1usize << 18) {
        // SAFETY: inside the mapping.
        unsafe { data.cast::<u32>().add(i).write(0xA000_0000 | i as u32) };
    }
    let (_out, out_ptr, out_gpu) = gpu.shared_buffer(1 << 16);
    // SAFETY: plain heap creation, views of a live buffer.
    let heap: ID3D12DescriptorHeap = unsafe {
        gpu.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
    }
    .unwrap();
    // SAFETY: as above.
    let (cpu, table, step) = unsafe {
        (
            heap.GetCPUDescriptorHandleForHeapStart().ptr,
            heap.GetGPUDescriptorHandleForHeapStart(),
            gpu.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize,
        )
    };
    let names = [
        "raw",
        "structured 24 at 24",
        "structured 16",
        "typed u32",
        "typed u16",
        "typed 4 x u32",
        "constant buffer",
        "raw, moved to 8",
    ];
    let view =
        |i: usize, format: i32, first: u64, count: u32, stride: u32, raw: bool, null: bool| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(format),
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: count,
                        StructureByteStride: stride,
                        Flags: if raw {
                            D3D12_BUFFER_SRV_FLAG_RAW
                        } else {
                            D3D12_BUFFER_SRV_FLAG_NONE
                        },
                    },
                },
            };
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu + i * step,
            };
            // SAFETY: a slot of our heap, a live buffer.
            unsafe {
                gpu.device.CreateShaderResourceView(
                    if null { None } else { Some(&buffer) },
                    Some(&desc),
                    at,
                )
            };
        };
    for base in [0, 8] {
        view(base, 39, 0, 1024, 0, true, false);
        view(base + 1, 0, 1, 170, 24, false, false);
        view(base + 2, 0, 0, 256, 16, false, false);
        view(base + 3, 42, 0, 1024, 0, false, false);
        view(base + 4, 57, 0, 2048, 0, false, false);
        view(base + 5, 3, 0, 256, 0, false, false);
        // 1,024 dwords from 0 made in a heap the card does not see, moved
        // on by 8 bytes (`descriptor::host::move_raw`), copied in.
        // SAFETY: plain heap creation, slots of live heaps.
        unsafe {
            let beside: ID3D12DescriptorHeap = gpu
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = beside.GetCPUDescriptorHandleForHeapStart();
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(39),
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: 1024,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            gpu.device
                .CreateShaderResourceView(&buffer, Some(&desc), at);
            let moved =
                crate::descriptor::host::move_raw(at, buffer.GetGPUVirtualAddress(), 4096, 8);
            println!("the raw view was moved: {moved}");
            gpu.device.CopyDescriptorsSimple(
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu + (base + 7) * step,
                },
                at,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            // SAFETY: a live buffer.
            BufferLocation: unsafe { buffer.GetGPUVirtualAddress() },
            SizeInBytes: 4096,
        };
        // SAFETY: a slot of our heap.
        unsafe {
            gpu.device.CreateConstantBufferView(
                Some(&desc),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu + (base + 6) * step,
                },
            )
        };
    }
    let table2 = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: table.ptr + 8 * step as u64,
    };
    let offsets = [0u32, 4092, 4096, 4104, 8192, 65536, 524_288, (1 << 20) - 4];
    for mode in [
        "one load (uniform)",
        "a load a thread",
        "constant buffer load",
        "Constant buffer load a thread",
    ] {
        println!("{mode}:");
        for (which, name) in names.iter().enumerate() {
            // SAFETY: our open list, live buffers.
            unsafe {
                std::ptr::write_bytes(out_ptr, 0x77, 1 << 16);
                gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                gpu.list.SetComputeRootSignature(&pass.root);
                gpu.list.SetPipelineState(&pass.pso);
                gpu.list.SetComputeRootDescriptorTable(1, table);
                gpu.list.SetComputeRootUnorderedAccessView(2, out_gpu);
                gpu.list.SetComputeRootDescriptorTable(3, table2);
                for (k, &offset) in offsets.iter().enumerate() {
                    let step = match mode.as_bytes()[0] {
                        b'o' => 0u32,
                        b'c' => 1,
                        b'C' => 16,
                        _ => 4,
                    };
                    // (A thread's loads end at the offset.)
                    let first = if step == 4 {
                        offset.saturating_sub(63 * 4)
                    } else {
                        offset
                    };
                    let constants = [which as u32, first, step, k as u32 * 256];
                    gpu.list
                        .SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    gpu.list.Dispatch(1, 1, 1);
                }
            }
            gpu.submit_and_wait();
            let found: Vec<String> = offsets
                .iter()
                .enumerate()
                .map(|(k, &offset)| {
                    let thread = if mode.as_bytes()[0] == b'a' {
                        (offset.min(63 * 4) / 4) as usize
                    } else {
                        0
                    };
                    // SAFETY: inside the mapping.
                    let word =
                        unsafe { out_ptr.cast::<u32>().add(k * 64 + thread).read_volatile() };
                    format!("{offset}: {word:#x}")
                })
                .collect();
            println!("  {name:20} {}", found.join("  "));
        }
    }
    // SAFETY: a plain query.
    println!("device: {:?}", unsafe {
        gpu.device.GetDeviceRemovedReason()
    });
}

/// Whether the card can read a texture's descriptor half written
/// (ignored: a measurement of the card, `SCARLETT_BENCH_S` seconds a way,
/// 5). Two slots change between a texture of 64x64 and one of 2048x2048
/// as fast as a thread can write them, while groups that each load the
/// descriptor anew ask its size and read its last texel: size and texel
/// of two textures are one descriptor half written. (Both lie in one heap
/// that is there as a whole: a read past the small one finds memory.)
#[test]
#[ignore]
fn descriptors_written_under_readers() {
    let Some(mut gpu) = WarpHarness::on(std::env::var_os("SCARLETT_BENCH_WARP").is_some()) else {
        return;
    };
    let seconds = std::env::var("SCARLETT_BENCH_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5u64);
    const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1,b0), DescriptorTable(SRV(t0,numDescriptors=2,flags=DESCRIPTORS_VOLATILE)), UAV(u0)"
cbuffer C : register(b0) { uint odd; }
Texture2D<float4> t[2] : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 g : SV_GroupID, uint i : SV_GroupIndex) {
    uint w, h, n;
    uint which = (g.x + odd) & 1;
    t[which].GetDimensions(0, w, h, n);
    uint r = (uint)(t[which].Load(int3(w - 1, h - 1, 0)).x * 255.0 + 0.5);
    // 0: small, 1: large, 2: no size of the two, 3: small with another texel, 4: large with another
    uint kind = (w == 64 && h == 64) ? (r == 17 ? 0 : 3) : (w == 2048 && h == 2048) ? (r == 34 ? 1 : 4) : 2;
    if (i == 0) {
        uint was;
        o.InterlockedAdd(kind * 4, 1, was);
        if (kind > 1) { o.Store(32, w); o.Store(36, h); o.Store(40, r); }
    }
}
"#;
    let pass = compile_cs(&gpu.device, SOURCE).expect("the pass must compile");
    let texture = |size: u64| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: size,
        Height: size as u32,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(28),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    // SAFETY: plain creation; each texture in its own half of the heap.
    let (heap, textures) = unsafe {
        let mut heap: Option<ID3D12Heap> = None;
        gpu.device
            .CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: 64 << 20,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                },
                &mut heap,
            )
            .unwrap();
        let heap = heap.unwrap();
        let textures = [(0u64, 64u64), (32 << 20, 2048)].map(|(at, size)| {
            let mut made: Option<ID3D12Resource> = None;
            gpu.device
                .CreatePlacedResource(
                    &heap,
                    at,
                    &texture(size),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
                .unwrap();
            made.unwrap()
        });
        (heap, textures)
    };
    // Fill them: 17 and 34 in every byte.
    for (texture, (size, byte)) in textures.iter().zip([(64u32, 17u8), (2048, 34)]) {
        let pitch = size * 4;
        let (from, data, _) = gpu.shared_buffer(u64::from(pitch) * u64::from(size));
        // SAFETY: the mapping holds the bytes; an open list, live resources.
        unsafe {
            std::ptr::write_bytes(data, byte, (pitch * size) as usize);
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&from),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT(28),
                            Width: size,
                            Height: size,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            gpu.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            gpu.list.ResourceBarrier(&[crate::host::transition(
                texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        gpu.submit_and_wait();
    }
    let view_heap = |visible: bool| -> ID3D12DescriptorHeap {
        // SAFETY: plain heap creation.
        unsafe {
            gpu.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: if visible {
                        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
                    } else {
                        D3D12_DESCRIPTOR_HEAP_FLAG_NONE
                    },
                    NodeMask: 0,
                })
        }
        .unwrap()
    };
    let (shown, kept) = (view_heap(true), view_heap(false));
    // SAFETY: live heaps.
    let (to, from, step) = unsafe {
        (
            shown.GetCPUDescriptorHandleForHeapStart().ptr,
            kept.GetCPUDescriptorHandleForHeapStart().ptr,
            gpu.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize,
        )
    };
    let at = |base: usize, i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base + i * step,
    };
    for (i, texture) in textures.iter().enumerate() {
        // SAFETY: slots of our heaps, live textures.
        unsafe {
            gpu.device
                .CreateShaderResourceView(texture, None, at(from, i));
            gpu.device
                .CreateShaderResourceView(texture, None, at(to, i));
        }
    }
    let bytes = |base: usize, i: usize| {
        // SAFETY: a heap's handle; what it points at is read if it is memory.
        let mut out = vec![0u8; step];
        crate::host::read_into((base + i * step) as *const u8, &mut out).then_some(out)
    };
    println!(
        "step {step}, the heaps' handles point at {:#x} and {:#x} (shown, kept)",
        to, from
    );
    for i in 0..2 {
        println!("  shown {i}: {:02x?}", bytes(to, i));
        println!("  kept  {i}: {:02x?}", bytes(from, i));
    }
    let same =
        bytes(to, 0).is_some() && bytes(to, 0) == bytes(from, 0) && bytes(to, 1) == bytes(from, 1);
    println!("the shown heap's memory is the descriptors' own bytes: {same}");
    let images = [bytes(from, 0), bytes(from, 1)];
    // SAFETY: a live heap.
    let table = unsafe { shown.GetGPUDescriptorHandleForHeapStart() };
    for way in [
        "view creation",
        "copies from a CPU heap",
        "one 32 byte store",
    ] {
        if way.starts_with("one") && !(same && step == 32) {
            continue;
        }
        let (_out, out_ptr, out_gpu) = gpu.shared_buffer(1 << 12);
        // SAFETY: the mapping.
        unsafe { std::ptr::write_bytes(out_ptr, 0, 1 << 12) };
        let stop = std::sync::atomic::AtomicBool::new(false);
        let writes = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|scope| {
            let device = gpu.device.clone();
            let (stop, writes, textures, images) = (&stop, &writes, &textures, &images);
            scope.spawn(move || {
                let mut k = 0usize;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for slot in 0..2 {
                        let which = (k + slot) & 1;
                        // SAFETY: slots of our heaps, live textures.
                        unsafe {
                            match way.as_bytes()[0] {
                                b'v' => device.CreateShaderResourceView(
                                    &textures[which],
                                    None,
                                    at(to, slot),
                                ),
                                b'c' => device.CopyDescriptorsSimple(
                                    1,
                                    at(to, slot),
                                    at(from, which),
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                ),
                                _ => store32(to + slot * step, images[which].as_deref().unwrap()),
                            }
                        }
                    }
                    k += 1;
                    writes.fetch_add(2, std::sync::atomic::Ordering::Relaxed);
                }
            });
            let started = std::time::Instant::now();
            let mut odd = 0u32;
            while started.elapsed().as_secs() < seconds {
                // SAFETY: our open list, live objects.
                unsafe {
                    gpu.list.SetDescriptorHeaps(&[Some(shown.clone())]);
                    gpu.list.SetComputeRootSignature(&pass.root);
                    gpu.list.SetPipelineState(&pass.pso);
                    gpu.list.SetComputeRootDescriptorTable(1, table);
                    gpu.list.SetComputeRootUnorderedAccessView(2, out_gpu);
                    for _ in 0..8 {
                        gpu.list
                            .SetComputeRoot32BitConstants(0, 1, (&raw const odd).cast(), 0);
                        gpu.list.Dispatch(65_535, 1, 1);
                        odd += 1;
                    }
                }
                gpu.submit_and_wait();
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        // SAFETY: the mapping, the card is done.
        let found: Vec<u32> = (0..11)
            .map(|i| unsafe { out_ptr.cast::<u32>().add(i).read_volatile() })
            .collect();
        println!(
            "{way}: {} writes; groups that saw the small texture {}, the large {}; no size of the two {}, the small size with another texel {}, the large size with another texel {}; the last such: {}x{} texel {}",
            writes.load(std::sync::atomic::Ordering::Relaxed),
            found[0],
            found[1],
            found[2],
            found[3],
            found[4],
            found[8],
            found[9],
            found[10]
        );
        // SAFETY: a plain query.
        println!("  device: {:?}", unsafe {
            gpu.device.GetDeviceRemovedReason()
        });
    }
    drop(heap);
}

/// 32 bytes to `to` (32 byte aligned) in one store, then a fence.
///
/// # Safety
/// `to` is 32 bytes of memory that may be written.
unsafe fn store32(to: usize, bytes: &[u8]) {
    #[target_feature(enable = "avx")]
    unsafe fn store(to: usize, bytes: *const u8) {
        use std::arch::x86_64::*;
        // SAFETY: the caller's.
        unsafe {
            _mm256_stream_si256(to as *mut __m256i, _mm256_loadu_si256(bytes.cast()));
            _mm_sfence();
        }
    }
    assert!(std::is_x86_feature_detected!("avx") && bytes.len() == 32 && to.is_multiple_of(32));
    // SAFETY: asked for above; the caller's memory.
    unsafe { store(to, bytes.as_ptr()) }
}
