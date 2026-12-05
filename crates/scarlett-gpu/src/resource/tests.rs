use super::*;
use crate::object::slot;

#[test]
fn a8_unorm_is_not_in_the_r8_typeless_family() {
    // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
    // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
    // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
    // so it must stand alone rather than fold into R8_TYPELESS.
    assert_eq!(family(60), 60);
    for f in 61..=64 {
        assert_eq!(family(f), 60);
    }
    assert_eq!(family(65), 65);
    // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
    assert_eq!(family(59), 53);
    assert_eq!(family(66), 66);
}

type Release = extern "system" fn(This) -> u32;
type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
type Address = extern "system" fn(This) -> u64;

const PROPERTIES: HeapProperties = HeapProperties {
    kind: 1,
    cpu_pages: 0,
    pool: 0,
    creation_nodes: 0,
    visible_nodes: 0,
};

fn buffer(width: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    }
}

fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        width,
        height,
        format,
        mip_levels: mips,
        layout: 0,
        ..buffer(0)
    }
}

fn heap(size: u64) -> This {
    let desc = HeapDesc {
        size,
        properties: PROPERTIES,
        alignment: 0,
        flags: 0,
    };
    let mut heap = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
        S_OK
    );
    heap
}

#[test]
fn heaps_are_zeroed_aligned_memory() {
    let heap = heap(1 << 20);
    // SAFETY: a heap we just made.
    let memory = unsafe { &(*heap.cast::<Heap>()).memory };
    assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
    let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
    slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
    // SAFETY: written above.
    assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
    assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

    let bad = HeapDesc {
        size: 1 << 20,
        properties: PROPERTIES,
        alignment: 3,
        flags: 0,
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
        E_INVALIDARG
    );
}

#[test]
fn device_setup_heap_properties_and_resources_at_addresses() {
    let device = crate::device::device();
    // GetCustomHeapProperties (0xd0): the struct comes back through the
    // hidden first argument, which is also returned.
    type Custom = extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
    let mut p = PROPERTIES;
    let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
    assert_eq!(back, &raw mut p);
    assert_eq!(
        (
            p.kind,
            p.cpu_pages,
            p.pool,
            p.creation_nodes,
            p.visible_nodes
        ),
        (4, 3, 1, 1, 1),
        "upload: custom, write-back, L0"
    );
    slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
    assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

    // 0x428: a buffer over memory the title owns, as the title asks.
    type At = extern "system" fn(
        This,
        u64,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Iid,
        *mut This,
    ) -> HRESULT;
    let memory = vec![0u8; 0x1_0000];
    let address = memory.as_ptr() as u64;
    let mut r = std::ptr::null();
    let create = slot::<At>(device, 0x428);
    let desc = buffer(0x1_0000);
    let null = std::ptr::null();
    assert_eq!(
        create(
            device,
            address,
            &desc,
            u32::MAX,
            null,
            &RESOURCE_IIDS[0],
            &mut r
        ),
        0
    );
    assert_eq!(slot::<Address>(r, 0x58)(r), address);
    assert_eq!(slot::<Release>(r, 0x10)(r), 0);
    // The title's memory is still there after the release.
    assert_eq!(memory[0xffff], 0);
    assert_ne!(
        create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
        0
    );
}

#[test]
fn sizes_cover_every_mip() {
    let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
    assert_eq!(size(&buffer(256)), Some(KIB_64));
    // Textures take their console layout and its alignment (4 KiB
    // standard swizzle when the description leaves it to the library):
    // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
    // the console.
    let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
    let rgba = texture(256, 256, 28, 0);
    assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
    let bc7 = footprint(&texture(512, 512, 98, 10));
    let console = AllocationInfo {
        size: 0x56000,
        alignment: 0x1000,
    };
    assert_eq!(bc7, Some(console));
    assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
    // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
    assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
    assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
    // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
    let linear = ResourceDesc {
        layout: 1,
        ..texture(100, 60, 28, 1)
    };
    assert_eq!(
        texture_layout(&linear).unwrap().planes[0]
            .layout
            .desc
            .swizzle
            .0,
        0
    );
    let display = ResourceDesc {
        layout: 0x10a,
        ..texture(100, 60, 28, 1)
    };
    assert_eq!(
        texture_layout(&display).unwrap().planes[0]
            .layout
            .desc
            .swizzle
            .0,
        10
    );

    let mut info = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    let descs = [buffer(100), texture(256, 256, 28, 0)];
    allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
    assert_eq!(
        info,
        AllocationInfo {
            size: KIB_64 + size(&descs[1]).unwrap(),
            alignment: KIB_64
        }
    );
    allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
    assert_eq!(info.size, u64::MAX);
}

#[test]
fn upload_footprints_follow_the_pc_rules() {
    let null = std::ptr::null();
    let mut layouts = [NO_FOOTPRINT; 2];
    let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
    let mut footprints = |desc: &ResourceDesc, first, count| {
        let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
        copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
        (layouts, rows, sizes, total)
    };
    // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
    let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
    assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
    // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
    // packed row, rounded up to 512.
    assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
    assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
    assert_eq!(t, l[1].offset + 256 * 29 + 200);
    // BC1: rows of 4x4 blocks, 8 bytes each.
    let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
    assert_eq!((r[0], s[0]), (16, 128));
    let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
    assert_eq!(t, u64::MAX, "no second subresource");
}

#[test]
fn depth_stencil_footprints_follow_the_pc_plane_order() {
    // Native D3D12 reports the same layout for both depth/stencil families
    // and their view formats. Mips vary fastest, then array slices, then planes.
    let expected = [
        (512, 39, 16, 8),
        (4_608, 39, 8, 4),
        (6_656, 39, 16, 8),
        (10_752, 39, 8, 4),
        (12_800, 60, 16, 8),
        (16_896, 60, 8, 4),
        (18_944, 60, 16, 8),
        (23_040, 60, 8, 4),
    ];
    for format in (19..=22).chain(44..=47) {
        let desc = ResourceDesc {
            depth_or_array_size: 2,
            ..texture(16, 8, format, 2)
        };
        let mut layouts = [NO_FOOTPRINT; 8];
        let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
        copyable_footprints(
            std::ptr::null(),
            &desc,
            0,
            8,
            512,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            sizes.as_mut_ptr(),
            &mut total,
        );

        assert_eq!(
            layouts.map(|l| (l.offset, l.format, l.width, l.height)),
            expected,
            "format {format}"
        );
        assert!(
            layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
            "format {format}"
        );
        assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
        assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
        assert_eq!(total, 24_072, "format {format}");
        assert!(subresource(&desc, 8).is_none(), "format {format}");
    }
}

/// An accessor must pin the full wrapper before a recording/slot owns it.
/// The first count is 1 with the old fabricated borrowed reference, so
/// this fails before exercising cache removal on the unfixed implementation.
#[cfg(windows)]
#[test]
fn native_buffer_lease_validates_owner_range_and_generation() {
    assert!(crate::host::host().is_some(), "D3D12 device required");
    let buffer = test_buffer(4096);
    let start = gpu_address(buffer);
    assert!(capture_native_buffer(buffer as usize, start, 16).is_none());
    let shadow = crate::shadow::find(start, 4096).unwrap();
    let lease = capture_native_buffer(buffer as usize, start + 32, 64).unwrap();
    assert_eq!(
        lease.gpu_address(),
        unsafe { lease.resource().GetGPUVirtualAddress() } + lease.offset()
    );
    assert_eq!(lease.len(), 64);
    let gpu = lease.gpu_address();
    assert_eq!(lease.offset_for_gpu_range(gpu, 64), Some(lease.offset()));
    assert_eq!(
        lease.offset_for_gpu_range(gpu + 63, 1),
        Some(lease.offset() + 63)
    );
    assert!(lease.offset_for_gpu_range(gpu + 63, 2).is_none());
    assert!(lease.offset_for_gpu_range(gpu, 0).is_none());
    assert!(lease.offset_for_gpu_range(gpu - 1, 1).is_none());
    assert!(lease.offset_for_gpu_range(gpu, u64::MAX).is_none());
    assert!(resolve_native_buffer(lease.token()).is_some());
    assert!(capture_native_buffer(buffer as usize, start + 4090, 8).is_none());
    assert!(capture_native_buffer(buffer as usize, start, 0).is_none());
    assert!(capture_native_buffer(buffer as usize, u64::MAX - 1, 4).is_none());
    assert!(capture_native_buffer(0, start, 16).is_none());
    assert_eq!(resource_release(buffer), 0);
    assert!(resolve_native_buffer(lease.token()).is_none());
    assert_eq!(lease.token.shadow_id, shadow.id());
}

#[cfg(windows)]
#[test]
fn native_texture_token_rejects_replaced_or_dead_backing() {
    assert!(
        crate::host::host().is_some(),
        "hardware device required for native lease test"
    );
    let null = std::ptr::null();
    let mut image = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &texture(4, 4, 28, 1),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut image
        ),
        S_OK
    );
    let old = host_copy(image).unwrap();
    let lease = capture_native_texture(image as usize).unwrap();
    let token = lease.token();
    assert!(resolve_native_texture(token).is_some());
    let cached = resource(image).host.made.lock().unwrap().take();
    drop(cached);
    assert!(resolve_native_texture(token).is_none());
    let replacement = host_copy(image).unwrap();
    let new = capture_native_texture(image as usize).unwrap();
    assert_ne!(new.token(), token);
    assert!(resolve_native_texture(token).is_none());
    assert_eq!(old.serial, lease.host.serial);
    assert_ne!(replacement.serial, old.serial);
    slot::<Release>(image, 0x10)(image);
    assert!(resolve_native_texture(new.token()).is_none());
    assert!(capture_native_texture(image as usize).is_none());
    assert_eq!(new.host.serial, replacement.serial);
    eprintln!("VALIDATED native_texture_token_rejects_replaced_or_dead_backing");
}

#[cfg(windows)]
#[test]
fn owned_texture_accessor_pins_the_wrapper_during_handoff() {
    if std::env::var_os("SCARLETT_TEST_NO_GPU").is_some() {
        eprintln!(
            "SKIP owned_texture_accessor_pins_the_wrapper_during_handoff: SCARLETT_TEST_NO_GPU is set"
        );
        return;
    }
    let Some(_host) = crate::host::host() else {
        eprintln!(
            "SKIP owned_texture_accessor_pins_the_wrapper_during_handoff: no host D3D12 device"
        );
        return;
    };
    let null = std::ptr::null();
    let mut image = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &texture(4, 4, 28, 1),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut image
        ),
        S_OK
    );
    let weak = std::sync::Arc::downgrade(&host_copy(image).unwrap());
    let held = host_resource(image).unwrap();
    assert_eq!(
        weak.strong_count(),
        2,
        "cache plus caller must own the wrapper"
    );
    // Model cache replacement/retirement without wall-clock delays or
    // unrelated global sweep state. No GPU commands name this texture.
    let cached = resource(image).host.made.lock().unwrap().take();
    drop(cached);
    assert_eq!(
        weak.strong_count(),
        1,
        "the caller alone keeps backing memory alive"
    );
    drop(held);
    assert_eq!(weak.strong_count(), 0);
    slot::<Release>(image, 0x10)(image);
    eprintln!("VALIDATED owned_texture_accessor_pins_the_wrapper_during_handoff");
}

/// Pointer-only recording paths must retain the exact wrapper, deduplicate
/// repeated references, and release it only when the recording is reset.
#[cfg(windows)]
#[test]
fn owned_texture_list_pin_outlives_cache_and_deduplicates() {
    if std::env::var_os("SCARLETT_TEST_NO_GPU").is_some() {
        eprintln!(
            "SKIP owned_texture_list_pin_outlives_cache_and_deduplicates: SCARLETT_TEST_NO_GPU is set"
        );
        return;
    }
    let Some(host) = crate::host::host() else {
        eprintln!(
            "SKIP owned_texture_list_pin_outlives_cache_and_deduplicates: no host D3D12 device"
        );
        return;
    };
    let null = std::ptr::null();
    let mut image = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &texture(4, 4, 28, 1),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut image
        ),
        S_OK
    );
    let copy = host_resource(image).unwrap();
    let weak = std::sync::Arc::downgrade(&copy);
    let list = host
        .new_list()
        .expect("a host list for the ownership regression");
    list.keep_texture(&copy);
    list.keep_texture(&copy);
    assert_eq!(weak.strong_count(), 3, "cache, caller, and one list pin");
    let cached = resource(image).host.made.lock().unwrap().take();
    drop(cached);
    drop(copy);
    assert_eq!(
        weak.strong_count(),
        1,
        "the recorded list alone owns the wrapper"
    );
    list.close();
    // This list was never submitted, so its allocator has no GPU users.
    list.reset();
    assert_eq!(weak.strong_count(), 0);
    slot::<Release>(image, 0x10)(image);
    eprintln!("VALIDATED owned_texture_list_pin_outlives_cache_and_deduplicates");
}
mod depth_stencil_transfer;
mod texture_transfer;

#[test]
fn committed_and_placed_resources_map_at_their_gpu_address() {
    let null = std::ptr::null();
    let mut committed = null;
    let hr = create_committed(
        null,
        &PROPERTIES,
        0,
        &buffer(256),
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut committed,
    );
    assert_eq!(hr, S_OK);
    let mut data = std::ptr::null_mut();
    assert_eq!(
        slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
        S_OK
    );
    assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
    // SAFETY: the buffer is at least 256 zeroed bytes.
    assert_eq!(unsafe { *data.add(255) }, 0);
    assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

    let heap = heap(4 * KIB_64);
    let place = |offset, desc: &ResourceDesc, out: &mut This| {
        create_placed(
            null,
            heap,
            offset,
            desc,
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            out,
        )
    };
    let mut placed = null;
    assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
    // SAFETY: a heap we made.
    let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
    assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
    let mut other = null;
    assert_eq!(
        place(4 * KIB_64, &buffer(1), &mut other),
        E_INVALIDARG,
        "past the end"
    );
    assert_eq!(
        place(100, &buffer(1), &mut other),
        E_INVALIDARG,
        "misaligned"
    );
    // The resource keeps the heap alive.
    assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
    assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
}

#[test]
fn texture_floor_scales_with_vram_budget() {
    const GIB: u64 = 1 << 30;
    assert_eq!(texture_floor_bytes(None), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
    assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
    assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
}

/// A placed texture viewed from a later level has a host copy of that
/// and the smaller levels; a view from an earlier one gets another.
#[cfg(windows)]
#[test]
fn a_placed_texture_is_kept_from_the_level_viewed() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    if crate::host::host().is_none() || !held_only() {
        return;
    }
    // 256x256 BC7, nine levels, 4 KiB blocks.
    let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let whole = placed_bytes(&desc).unwrap();
    let part = placed_bytes_from(&desc, 2).unwrap();
    assert!(part * 8 < whole, "{part} of {whole}");
    assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
    // SAFETY: memory of our own that stays.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            whole as usize,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    let texture = texture_at(at as u64, &desc).unwrap();
    want_level(texture, 2);
    let copy = host_copy(texture).unwrap();
    // SAFETY: a live texture.
    let d = unsafe { copy.texture.GetDesc() };
    assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
    want_level(texture, 5);
    assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
    want_level(texture, 0);
    let more = host_copy(texture).unwrap();
    // SAFETY: as above.
    let d = unsafe { more.texture.GetDesc() };
    assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
    assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn freed_ranges_join_and_stay_bounded() {
    let mut r = Vec::new();
    note_range(&mut r, 0x1000, 0x2000, 3);
    note_range(&mut r, 0x2000, 0x3000, 3);
    assert_eq!(r, [(0x1000, 0x3000)], "one goes on from the last");
    note_range(&mut r, 0x8000, 0x9000, 3);
    note_range(&mut r, 0x5000, 0x6000, 3);
    assert_eq!(r.len(), 3);
    note_range(&mut r, 0x100, 0x200, 3);
    assert_eq!(r, [(0x100, 0x9000)], "past the most, all as one");
}

#[test]
fn placed_in_finds_the_textures_that_start_in_a_range() {
    let mut map = std::collections::BTreeMap::new();
    for at in [0x1000u64, 0x1fff, 0x2000, 0x5000] {
        map.insert((at, [7u32; 14]), ());
        map.insert((at, [0u32; 14]), ());
    }
    let keys = placed_in(&map, &[(0x1000, 0x2000), (0x5000, 0x5000)]);
    let starts: Vec<u64> = keys.iter().map(|k| k.0).collect();
    assert_eq!(starts, [0x1000, 0x1000, 0x1fff, 0x1fff]);
}

/// A placed texture whose memory is freed leaves the table: the next
/// view there makes a texture of what is there then. The title resource
/// made before stays valid (slots made earlier name it).
#[cfg(windows)]
#[test]
fn a_placed_texture_is_forgotten_when_its_memory_is_freed() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    let desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
    let whole = placed_bytes(&desc).unwrap();
    // SAFETY: memory of our own that stays.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            whole as usize,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as u64;
    let first = texture_at(at, &desc).unwrap();
    assert_eq!(texture_at(at, &desc), Some(first));
    // Memory elsewhere goes: it stays.
    placed_freed(at + whole, 0x10000);
    forget_placed();
    assert_eq!(placed_known(at, &desc), Some(first));
    // Its own memory goes (from its first page on).
    placed_freed(at, 0x1000);
    forget_placed();
    assert_eq!(placed_known(at, &desc), None);
    let second = texture_at(at, &desc).unwrap();
    assert_ne!(second, first);
    assert_eq!(placed_known(at, &desc), Some(second));
    // The first is still a texture of that memory.
    assert_eq!(title_texture(first).map(|t| t.1), Some(at as usize));
}
