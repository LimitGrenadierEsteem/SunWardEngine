use super::with_title;

/// Run this in separate processes with SCARLETT_PREP_PROFILE=0 and =1:
/// neither profiling nor an early-stop request may change which pages read.
/// Working-set state can change during the test; successful reads are not
/// evidence of page-ins and no particular resident-page count is assumed.
#[test]
fn readable_handles_uncommitted_holes_and_early_stops() {
    use windows_sys::Win32::System::Memory::*;
    const PAGE: usize = 4096;
    // SAFETY: a private reservation. Only its first and third pages are
    // committed and touched; readable probes the missing page safely.
    unsafe {
        let base =
            VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        assert_eq!(
            VirtualAlloc(base.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE),
            base.cast()
        );
        assert_eq!(
            VirtualAlloc(base.add(2 * PAGE).cast(), PAGE, MEM_COMMIT, PAGE_READWRITE),
            base.add(2 * PAGE).cast()
        );
        base.write(0x5a);
        base.add(2 * PAGE).write(0xa5);
        assert_eq!(super::readable(base as usize, 3 * PAGE, false), (2, 3));
        assert_eq!(super::readable(base as usize, 3 * PAGE, true), (1, 3));
        assert_eq!(
            super::readable(base.add(2 * PAGE) as usize, PAGE, true),
            (1, 1)
        );
        assert_eq!(
            super::readable(base.add(PAGE - 1) as usize, 2, true),
            (1, 2)
        );
        assert_ne!(VirtualFree(base.cast(), PAGE, MEM_DECOMMIT), 0);
        assert_eq!(super::readable(base as usize, 3 * PAGE, true), (0, 3));
        assert_eq!(super::readable(base as usize, 3 * PAGE, false), (1, 3));
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Title memory whose tail is reserved and not committed reads through
/// the copy as its bytes and then zeros, without a fault; so does
/// memory a page of which is taken away between two reads, and the
/// zeros are zeros whatever the read buffer held before.
#[test]
fn an_uncommitted_tail_reads_as_zeros() {
    use windows_sys::Win32::System::Memory::*;
    const HEAD: usize = 0xb_0000;
    const SIZE: usize = 0x20_0000;
    // SAFETY: a private reservation of our own; only committed pages
    // are written in place, and nothing else reads them in place.
    unsafe {
        // The read buffer holds something else first.
        let other = vec![0x77u8; SIZE];
        with_title(other.as_ptr(), SIZE, |bytes| {
            assert!(bytes.iter().all(|&b| b == 0x77))
        });
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        assert_eq!(
            VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE),
            base.cast()
        );
        base.write_bytes(0x5a, HEAD);
        with_title(base, SIZE, |bytes| {
            assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
            assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
        });
        // The title takes a page in the middle away: zeros from then
        // on, the rest as before.
        assert_ne!(
            VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT),
            0
        );
        with_title(base, SIZE, |bytes| {
            assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
            assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
            assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
            assert!(bytes[HEAD..].iter().all(|&b| b == 0));
        });
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

/// The texture both device-loss runs named last (16 texels wide, 4 or 8
/// high, format 10, layout 0x100, console flags 0x300000; its memory
/// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
/// 0xf00, so that a page line runs through it): what the detiling is
/// given and what it writes are the same read in place and read through
/// the copy, and the rows it writes end where the staging buffer the
/// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
/// 1,920 for 8).
#[test]
fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
    use windows_sys::Win32::System::Memory::*;
    for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
        // The description as the log printed it, word for word.
        let words: [u32; 14] = [
            3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0,
        ];
        // SAFETY: fourteen words are a resource description (56 bytes,
        // plain numbers).
        let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
        let layout = crate::resource::texture_layout(&desc)
            .expect("a console layout")
            .planes[0]
            .layout
            .clone();
        let size = layout.size as usize;
        let (row, pitch) = (16 * 8, 256usize);
        assert!(
            size >= row * height as usize,
            "the layout holds every texel"
        );
        // Committed pages and a reserved one after them; the texture
        // begins `within` bytes into the first, as the title placed it.
        // SAFETY: our own reservation; the committed part is written
        // and read in place, by this thread alone.
        unsafe {
            let pages = size.div_ceil(4096) + 1;
            let base = VirtualAlloc(
                std::ptr::null(),
                (pages + 1) * 4096,
                MEM_RESERVE,
                PAGE_NOACCESS,
            )
            .cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(
                VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE),
                base.cast()
            );
            for i in 0..pages * 4096 {
                base.add(i).write((i * 7 + i / 251) as u8);
            }
            let memory = base.add(within);
            let in_place = std::slice::from_raw_parts(memory, size);
            // The bytes: the same in place and through the copy.
            with_title(memory, size, |copied| assert_eq!(copied, in_place));
            // What the detiling writes: the same, and inside the bytes
            // the host's staging buffer for this texture has.
            let staged = (height as usize - 1) * pitch + row;
            assert_eq!(staged, if height == 4 { 896 } else { 1920 });
            let detile = |tiled: &[u8]| {
                // The slice `Staging::detile` hands over: whole rows.
                let mut linear = vec![0xeeu8; pitch * height as usize];
                layout
                    .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                    .expect("detiled");
                linear
            };
            let direct = detile(in_place);
            let through = with_title(memory, size, |copied| detile(copied));
            assert_eq!(direct, through);
            for y in 0..height as usize {
                assert!(
                    direct[y * pitch..][..row].iter().any(|&b| b != 0xee),
                    "row {y} written"
                );
                assert!(
                    direct[y * pitch + row..(y + 1) * pitch]
                        .iter()
                        .all(|&b| b == 0xee),
                    "nothing past row {y}"
                );
            }
            // A buffer of exactly the staged bytes is enough.
            let mut exact = vec![0u8; staged];
            layout
                .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                .expect("the staging buffer's bytes are enough");
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }
}
