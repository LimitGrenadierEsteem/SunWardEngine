use super::*;

/// The title wrote the pages of a guarded texture through another view
/// of them: the fault at that view is the guard's to see, and the
/// guarded view's next check reports the pages written.
#[test]
fn a_write_through_another_view_is_reported_at_the_guarded_one() {
    const SIZE: usize = 2 * BLOCK;
    let (section, guarded, other) = two_views(SIZE);
    let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
    // The first check takes it in (and every view of its pages).
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    // Writing through the other view faults into the handler, which
    // opens that view and the guarded one: the next check sees it.
    // SAFETY: the second view, read-write once the handler has opened it.
    unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
    assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
    assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
    drop_views(section, &[guarded, other], SIZE);
}

/// A view of guarded pages is mapped anew: it is writable, so the
/// guarded view checks its pages again (and guards the new view).
#[test]
fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
    const SIZE: usize = 2 * BLOCK;
    let (section, guarded, other) = two_views(SIZE);
    let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    title_memory_remapped(other, SIZE);
    crate::inplace::title_memory_view(other, SIZE, section, 0);
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
    drop_views(section, &[guarded, other], SIZE);
}

/// A write of the runtime's own, told at one view of the pages
/// (`writing`): the other views' next checks report the pages written.
#[test]
fn a_write_told_at_one_view_is_reported_at_the_others() {
    const SIZE: usize = 2 * BLOCK;
    let (section, guarded, other) = two_views(SIZE);
    let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    writing(other + BLOCK, BLOCK);
    assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
    assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
    // Half a page and the next: both blocks, not just the first's.
    writing(other + BLOCK / 2, BLOCK);
    assert_eq!(
        guard(guarded, guarded + SIZE),
        Some(vec![pages(0), pages(1)])
    );
    drop_views(section, &[guarded, other], SIZE);
}

/// Both views of the pages are checked, each for a copy of its own
/// (the title shows one physical page at several addresses, and each
/// address has its host copy): a write through either is reported at
/// both, whichever is checked first. Guarding the pages for the first
/// view's check must not note the second view clean, or its copy would
/// keep the bytes from before the write.
#[test]
fn a_write_is_reported_at_every_checked_view() {
    const SIZE: usize = 2 * BLOCK;
    let (section, one, two) = two_views(SIZE);
    let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
    assert_eq!(
        guard(one, one + SIZE),
        Some(vec![pages(one, 0), pages(one, 1)])
    );
    assert_eq!(
        guard(two, two + SIZE),
        Some(vec![pages(two, 0), pages(two, 1)]),
        "the second view's first check"
    );
    assert_eq!(
        guard(one, one + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    assert_eq!(
        guard(two, two + SIZE),
        Some(Vec::new()),
        "nothing written yet"
    );
    // SAFETY: the second view, read-write once the handler has opened it.
    unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
    assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
    assert_eq!(
        guard(two, two + SIZE),
        Some(vec![pages(two, 1)]),
        "written through this view, checked second"
    );
    // SAFETY: the first view, as above.
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
    assert_eq!(
        guard(one, one + SIZE),
        Some(vec![pages(one, 0)]),
        "written through this view, checked second"
    );
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
    drop_views(section, &[one, two], SIZE);
}

/// A write opens the view it goes through and no other: the others stay
/// read-only, are told as written, and take writes of their own.
#[test]
fn a_write_opens_the_view_it_goes_through() {
    let (section, one, two) = two_views(BLOCK);
    let page = |view: usize| view / PAGE;
    for view in [one, two] {
        assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
    }
    // SAFETY (all): a view, opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert!(writable(two) && !writable(one));
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert!(writable(two) && writable(one));
    assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
    assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
    // Written at the view that was left as it was, after the other.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert_eq!(
        guard(one, one + BLOCK),
        Some(vec![page(one)]),
        "not clean, though never opened"
    );
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    // Of a page that was told at one view, a kernel write to the other
    // finds it open.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert!(!writable(one));
    writing(one, 8);
    assert!(writable(one));
    drop_views(section, &[one, two], BLOCK);
}

/// A block the title has just written is not made read-only, and is told
/// as written at each asking, at every view of it, until it has rested.
#[test]
fn a_block_just_written_rests() {
    let (section, one, two) = two_views(BLOCK);
    let page = one / PAGE;
    let rests = |rests: bool| {
        REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }))
    };
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    rests(true);
    assert_eq!(
        guard(one, one + BLOCK),
        Some(Vec::new()),
        "nothing written: as it was"
    );
    // SAFETY (all): a view, opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    for _ in 0..3 {
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(writable(two), "no fault for the next write");
        assert!(
            writes(two, two + BLOCK, true).is_some()
                && !published(two, two + BLOCK)
                && !published(one, one + BLOCK)
        );
        unsafe { ((two + 8) as *mut u8).write(1) };
    }
    rests(false);
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    assert!(!writable(two) && !writable(one));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
}

/// What is put in beside a guard is told at every view, once, and the
/// block stays read-only; until it has had its share.
#[test]
fn what_the_title_puts_in_beside_a_guard_is_told() {
    let (section, one, two) = two_views(BLOCK);
    crate::title_memory_section(section, BLOCK as u64, true);
    let page = |view: usize| view / PAGE;
    for view in [one, two] {
        assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
    }
    assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
    put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
    let put = |byte: u8| loop {
        // SAFETY: a byte of the section's only page.
        let done = put_beside(one / BLOCK, 1, |delta| unsafe {
            ((one + 100).wrapping_add(delta) as *mut u8).write(byte)
        });
        // (Other tests hold changes of mapping.)
        if done != Beside::Cannot {
            return done;
        }
    };
    for round in 1..4 {
        assert_eq!(put(round), Beside::Done);
        // SAFETY: the view the title reads it by.
        assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
        assert!(
            !writable(one)
                && !writable(two)
                && !published(one, one + BLOCK)
                && !published(two, two + BLOCK)
        );
        for view in [two, one] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
            assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
        }
    }
    for _ in 0..crate::titlewrite::MOST {
        assert_eq!(put(9), Beside::Done);
    }
    assert_eq!(put(9), Beside::Full);
    // A refresh between gives it its share again.
    assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
    assert_eq!(put(9), Beside::Done);
    // Opened by a fault, it is told by that.
    assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
    // SAFETY: a view, opened by the handler.
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert_eq!(
        put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")),
        Beside::Cannot
    );
    assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    drop_views(section, &[one, two], BLOCK);
    crate::title_memory_section_gone(section);
}

#[test]
fn physical_alias_fingerprint_sees_writes_in_other_view() {
    let (section, one, two) = two_views(2 * BLOCK);
    crate::title_memory_section(section, (2 * BLOCK) as u64, true);
    // The helper registered views before the section existed. Re-register
    // only these test views, matching the runtime's section-first order.
    for at in [one, two] {
        crate::inplace::views_gone(at, 2 * BLOCK);
        crate::inplace::title_memory_view(at, 2 * BLOCK, section, 0);
    }
    let baseline = crate::texture::fingerprint(one as u64, (2 * BLOCK) as u64);
    {
        let _mapped = title_memory_reading();
        assert!(crate::inplace::beside(one, 2 * BLOCK).is_some());
        let a = crate::inplace::beside_existing(one, 2 * BLOCK).unwrap();
        let b = crate::inplace::beside_existing(two, 2 * BLOCK).unwrap();
        assert_eq!(a, b);
        assert!(crate::inplace::beside_existing(one, 0).is_none());
    }
    assert_eq!(
        baseline,
        crate::texture::fingerprint(two as u64, (2 * BLOCK) as u64)
    );
    unsafe {
        (two as *mut u8).write_volatile(193);
    }
    let changed = crate::texture::fingerprint(one as u64, (2 * BLOCK) as u64);
    assert_ne!(baseline, changed);
    assert_eq!(
        changed,
        crate::texture::fingerprint(two as u64, (2 * BLOCK) as u64)
    );
    drop_views(section, &[one, two], 2 * BLOCK);
    crate::title_memory_section_gone(section);
}

/// Stores that fault, and copies, as the title makes them: what is there
/// after, the block's guard and what the next asking says.
#[test]
fn stores_and_copies_of_the_title_leave_the_guard() {
    use std::sync::atomic::{AtomicU32, Ordering};
    unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
        // SAFETY: by the caller.
        unsafe { std::ptr::copy(from, to, n) };
        to
    }
    const SIZE: usize = 2 * BLOCK;
    let (section, one, two) = two_views(SIZE);
    crate::title_memory_section(section, SIZE as u64, true);
    let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
    assert_eq!(guard(one, one + SIZE), Some(pages(one)));
    assert_eq!(guard(two, two + SIZE), Some(pages(two)));
    let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
    crate::titlewrite::ON_IN_TEST.set(true);
    let copy = if copy == real as *const () as usize {
        crate::titlewrite::copy_for_test(real as *const () as usize)
    } else {
        copy
    };
    // SAFETY: of that signature.
    let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 =
        unsafe { std::mem::transmute(copy) };
    // No change of mapping meanwhile but the other tests' moments of it:
    // a store that meets one opens the block, as before.
    let mut kept = 0;
    let quiet = || {
        while title_memory_reading_now().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    for round in 1..200u32 {
        quiet();
        // SAFETY (all): words of the view.
        unsafe { ((one + 64) as *mut u32).write_volatile(round) };
        let was =
            unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
        assert_eq!(
            (was, unsafe { ((one + 64) as *const u32).read_volatile() }),
            (round, round - 1)
        );
        let bytes = vec![round as u8; 3000 + round as usize];
        // Over the end of the first block.
        assert_eq!(
            unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize,
            one + BLOCK - 1000
        );
        let there =
            unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
        assert!(
            there == bytes
                && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() }
                    != round as u8
        );
        kept += usize::from(!writable(one) && !writable(two));
        for view in [one, two] {
            assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
            assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
        }
    }
    assert!(
        kept > 10,
        "the guard stayed {kept} times: {:?}",
        crate::titlewrite::DONE
    );
    // What is there already is not written: nothing to tell.
    for k in 0..10 {
        // SAFETY (all): as above.
        unsafe { ((one + 64) as *mut u32).write_volatile(198) };
        let same =
            unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
        unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
        assert!(!writable(one) && !writable(two), "{k}");
    }
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    // Many stores to a block: it is opened.
    quiet();
    for k in 0..20 {
        unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
    }
    assert!(writable(one));
    crate::titlewrite::ON_IN_TEST.set(false);
    drop_views(section, &[one, two], SIZE);
    crate::title_memory_section_gone(section);
}
