use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

fn texture(size: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size),
        Height: size,
        DepthOrArraySize: 1,
        MipLevels: 0,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

fn committed(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    flags: D3D12_HEAP_FLAGS,
    desc: &D3D12_RESOURCE_DESC,
) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let state = if kind == D3D12_HEAP_TYPE_UPLOAD {
        D3D12_RESOURCE_STATE_GENERIC_READ
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let mut out = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }
        .expect("committed");
    out.unwrap()
}

fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
    let began = std::time::Instant::now();
    let all: Vec<_> = std::thread::scope(|s| {
        (0..threads)
            .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let took = began.elapsed().as_secs_f64() * 1e3;
    println!(
        "{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each",
        took * 1e3 / n as f64
    );
    drop(all);
}

/// What a look at how much of a texture is there costs: by questions to
/// the host, and by the runtime's record of its views.
#[test]
#[ignore = "a measurement, not a check"]
fn look_costs() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    const BLOCK: usize = 64 << 10;
    for (name, blocks, there) in [
        ("350 KB, all there", 6, 6),
        ("22 MB, all there", 350, 350),
        ("22 MB, 1 MB there", 350, 16),
    ] {
        let make = || {
            // SAFETY: a reservation of our own, of which the first part
            // is committed and touched.
            unsafe {
                let at = VirtualAlloc(
                    std::ptr::null(),
                    blocks * BLOCK,
                    MEM_RESERVE,
                    PAGE_READWRITE,
                );
                VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                at as usize
            }
        };
        let (asked, noted) = (make(), make());
        for block in 0..there {
            crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
        }
        for (how, at) in [("asking the host", asked), ("by the views", noted)] {
            const N: u32 = 200;
            let began = std::time::Instant::now();
            for _ in 0..N {
                assert_eq!(
                    super::mapped_bytes(at as *const u8, blocks * BLOCK),
                    (there * BLOCK) as u64
                );
            }
            println!(
                "{name}, {how}: {:.1} us a look",
                began.elapsed().as_secs_f64() * 1e6 / f64::from(N)
            );
        }
        crate::inplace::views_gone(noted, blocks * BLOCK);
    }
}

/// The digest tells every length and every changed byte apart, zeros
/// among them.
#[test]
fn digest_matches_legacy_vectors() {
    for (n, expected) in [
        (0usize, 0xc5a718dea03f8951e234e420255d53edu128),
        (1usize, 0x08afa10cf81a3973a7a5e713ad91cbebu128),
        (7usize, 0x03280b148608885f213db917aad054dbu128),
        (8usize, 0xfdc13ebba4fbb9d9c90abf08427403beu128),
        (63usize, 0x4ff0018f8d54418b4f24263ac12b008cu128),
        (64usize, 0x9aac06bbcb54cee69819c9f81ccb49ecu128),
        (65usize, 0xf387536229e20f5d2e177fe9973530dfu128),
        (127usize, 0x4aa77a42dcf830801acf638ea4ece3c3u128),
        (128usize, 0xd03058770c98ecbb32b4d3cc80711c8bu128),
        (129usize, 0x0bf684889b7205b294b94625fba93fafu128),
        (4096usize, 0x9adf5c55107455a69b9b7b975210d5b1u128),
        (4097usize, 0x522ec894e0abed71258e7daa5b307aa0u128),
    ] {
        let bytes: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        assert_eq!(super::digest(&bytes).0, expected);
    }
}

#[test]
fn a_digest_tells_bytes_apart() {
    use super::digest;
    let zeros = [0u8; 400];
    let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
    for at in 0..400 {
        for value in [1u8, 0x80, 0xff] {
            let mut bytes = zeros;
            bytes[at] = value;
            seen.push(digest(&bytes));
        }
    }
    let text: Vec<u8> = (0..400u32).map(|i| (i * 37 >> 2) as u8).collect();
    for at in 0..399 {
        let mut bytes = text.clone();
        bytes.swap(at, at + 1);
        if bytes != text {
            seen.push(digest(&bytes));
        }
    }
    seen.push(digest(&text));
    let n = seen.len();
    seen.sort_unstable_by_key(|d| d.0);
    seen.dedup();
    assert_eq!(seen.len(), n);
    assert_eq!(digest(&text), digest(&text.clone()));
}

/// What a texture met for the first time costs, by step, in
/// milliseconds a megabyte on one thread: for whether a store of
/// detiled copies on disk could be worth it (its key is a hash of the
/// title's bytes, so reading and hashing them stay; `SCARLETT_BENCH_FILE`
/// is a big file to read past the system's cache).
#[test]
#[ignore = "a measurement, not a check"]
fn cold_texture_costs() {
    let Some(host) = crate::host::host() else {
        return;
    };
    let desc = [
        3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0,
    ];
    // SAFETY: 56 bytes in the description's layout.
    let desc = unsafe {
        desc.as_ptr()
            .cast::<crate::resource::ResourceDesc>()
            .read_unaligned()
    };
    let layout = crate::resource::texture_layout(&desc).unwrap().planes[0]
        .layout
        .clone();
    let size = layout.size as usize;
    let title: Vec<u8> = (0..size)
        .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
        .collect();
    let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
    // SAFETY: the mapping.
    let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
    let mut read = vec![0u8; size];
    const N: u32 = 200;
    let per_mb =
        |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
    let timed = |what: &str, f: &mut dyn FnMut()| {
        f();
        let started = std::time::Instant::now();
        (0..N).for_each(|_| f());
        println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
    };
    timed("read through the kernel or a safe copy", &mut || {
        std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
    });
    timed("blake3", &mut || {
        std::hint::black_box(blake3::hash(&title));
    });
    timed("digest", &mut || {
        std::hint::black_box(super::digest(&title));
    });
    timed("detiled into upload memory", &mut || {
        let mut at = 0;
        for (mip, m) in layout.mips.iter().enumerate() {
            let pitch = (m.width as usize * 16).next_multiple_of(256);
            let len = pitch * m.height as usize;
            layout
                .detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len)
                .unwrap();
            at += len.next_multiple_of(512);
        }
    });
    timed("copied into upload memory", &mut || {
        up[..size].copy_from_slice(&title)
    });
    if let Some(file) = std::env::var_os("SCARLETT_BENCH_FILE") {
        use std::os::windows::fs::{FileExt, OpenOptionsExt};
        const NO_BUFFERING: u32 = 0x2000_0000;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(NO_BUFFERING)
            .open(file)
            .unwrap();
        let len = file.metadata().unwrap().len();
        let mut block = vec![0u8; size + 4096];
        let skew = block.as_ptr().align_offset(4096);
        let n = size / 4096 * 4096;
        let mut at = 0u64;
        timed("read from the disk, one request at a time", &mut || {
            at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
            file.seek_read(&mut block[skew..skew + n], at).unwrap();
        });
    }
}

#[test]
#[ignore = "a measurement, not a check"]
fn allocation_costs() {
    let Some(host) = crate::host::host() else {
        return;
    };
    let device = &host.device;
    let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
    const N: usize = 1000;
    for size in [128u32, 512, 1024] {
        let (t, b) = (
            texture(size),
            buffer(u64::from(size * size) * 4 / 3 + 65536),
        );
        println!("-- BC7 {size}x{size}");
        for threads in [1, 4, 8] {
            timed("texture committed", N, threads, &|_| {
                committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t)
            });
            timed("texture committed not zeroed", N, threads, &|_| {
                committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t)
            });
            let mapped = |flags| {
                let b = &b;
                move |_| {
                    let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                    let mut data = std::ptr::null_mut();
                    // SAFETY: a live upload buffer.
                    unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                    // SAFETY: the first byte of the mapping (its first touch).
                    unsafe { data.cast::<u8>().write_volatile(1) };
                    r
                }
            };
            timed(
                "staging committed and mapped",
                N,
                threads,
                &mapped(D3D12_HEAP_FLAG_NONE),
            );
            timed(
                "staging committed and mapped, not zeroed",
                N,
                threads,
                &mapped(not_zeroed),
            );
        }
        // SAFETY: plain query.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
        let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
        let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
            .map(|_| {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: per_heap as u64 * info.SizeInBytes,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                    ..Default::default()
                };
                let mut heap = None;
                // SAFETY: plain creation.
                unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                heap.unwrap()
            })
            .collect();
        let place = |i: usize| {
            let mut out: Option<ID3D12Resource> = None;
            let at = (i % per_heap) as u64 * info.SizeInBytes;
            // SAFETY: a part of a live heap no other texture has.
            unsafe {
                device.CreatePlacedResource(
                    &heaps[i / per_heap],
                    at,
                    &t,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
            }
            .expect("placed");
            out.unwrap()
        };
        timed("texture placed in 64 MB heaps", N, 1, &place);
        timed("texture placed in 64 MB heaps", N, 8, &place);
    }
}
