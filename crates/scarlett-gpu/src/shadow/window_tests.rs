use super::{
    WINDOW, cover, default_card_limits_mb, default_window_memory_budgets, grid, holder,
    longest_tail, resolve_card_limits, resolve_window_memory_budgets, tail_of, window_grid,
    window_of,
};

#[test]
fn card_limits_scale_with_local_vram_budget() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
    assert_eq!(default_card_limits_mb(None), (16, 512));
    assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
    assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
    assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

    // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
    assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
    assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
    assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
    assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

    // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
    assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
    assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
    assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
    assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

    // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
    assert_eq!(
        resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)),
        (8 * MIB, 4096 * MIB)
    );
    assert_eq!(
        resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)),
        (MIB, 1024 * MIB)
    );
    assert_eq!(
        resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)),
        (u64::MAX, u64::MAX)
    );
    assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
}

#[test]
fn loose_window_memory_budgets_scale_with_local_vram_budget() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    assert_eq!(default_window_memory_budgets(None, false), (0, 0));
    assert_eq!(default_window_memory_budgets(Some(3 * GIB), false), (0, 0));
    assert_eq!(
        default_window_memory_budgets(Some(8 * GIB), false),
        (64 * MIB, 128 * MIB)
    );
    assert_eq!(
        default_window_memory_budgets(Some(12 * GIB), false),
        (96 * MIB, 192 * MIB)
    );
    assert_eq!(
        default_window_memory_budgets(Some(16 * GIB), false),
        (128 * MIB, 256 * MIB)
    );
    assert_eq!(
        default_window_memory_budgets(Some(24 * GIB), false),
        (192 * MIB, 384 * MIB)
    );
    assert_eq!(
        default_window_memory_budgets(Some(32 * GIB), false),
        (256 * MIB, 512 * MIB)
    );
    assert_eq!(
        default_window_memory_budgets(Some(48 * GIB), false),
        (256 * MIB, 512 * MIB)
    );
    assert_eq!(
        default_window_memory_budgets(Some(16 * GIB), true),
        (128 * MIB, 0)
    );
}

#[test]
fn explicit_window_memory_budgets_override_auto_limits() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    assert_eq!(
        resolve_window_memory_budgets(Some(16 * GIB), false, Some(0), Some(1024)),
        (0, 1024 * MIB)
    );
    assert_eq!(
        resolve_window_memory_budgets(Some(16 * GIB), true, None, Some(64)),
        (128 * MIB, 64 * MIB)
    );
    assert_eq!(
        resolve_window_memory_budgets(None, false, Some(u64::MAX), Some(u64::MAX)),
        (u64::MAX, u64::MAX)
    )
}

/// An ask that may take any window takes the longest that holds all of
/// it, and none that holds only a part.
#[test]
fn an_ask_takes_the_longest_window_that_holds_it() {
    let cell = 0xd_1200_0000u64;
    let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
    assert_eq!(holder([].into_iter(), ask, end), None);
    let there = [
        (cell, 0x4_0000),             // ends below the ask
        (cell + 0x8_0000, 0x2_0000),  // holds its first half only
        (cell + 0x8_0000, 0x4_0000),  // holds it
        (cell + 0x4_0000, 0x10_0000), // holds it, longer
        (cell + 0xa_0000, 0x40_0000), // begins above it
    ];
    assert_eq!(
        holder(there.into_iter(), ask, end),
        Some((cell + 0x4_0000, 0x10_0000))
    );
    // Of two as long, the one that begins lower.
    let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
    assert_eq!(
        holder(two.into_iter(), ask, end),
        Some((cell + 0x4_0000, 0x8_0000))
    );
}

/// What windows lie over counts each byte once.
#[test]
fn overlapping_windows_cover_their_memory_once() {
    assert_eq!(cover([].into_iter()), 0);
    let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
    assert_eq!(cover(apart.into_iter()), 0x8_0000);
    // One inside another, one overlapping its end, one touching.
    let over = [
        (0x10_0000u64, 0x10_0000u64),
        (0x14_0000, 0x4_0000),
        (0x1c_0000, 0x8_0000),
        (0x24_0000, 0x4_0000),
    ];
    assert_eq!(cover(over.into_iter()), 0x18_0000);
}

/// A tail runs from the ask's page to the end of its 4 MiB cell, and an
/// ask takes the longest tail there is that holds it.
#[test]
fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
    let cell = 0xd_1200_0000u64;
    let ask = cell + 0x12_3456;
    assert_eq!(
        tail_of(ask, ask + 1),
        (cell + 0x10_0000, WINDOW - 0x10_0000)
    );
    // The cell's first page: the whole cell, the window there always was.
    assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
    let end = cell + WINDOW;
    let tail = |from: u64| (cell + from, WINDOW - from);
    // Nothing there, or only tails that begin above the ask.
    assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
    assert_eq!(
        longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1),
        None
    );
    // The longest of those that hold the ask; windows that do not reach
    // the cell's end (cut on a finer grid for asks with a length) and
    // windows of other cells are not tails.
    let there = [
        (cell - WINDOW, WINDOW),
        (cell, 0x4_0000),
        tail(0x8_0000),
        tail(0x10_0000),
        (cell + 0x10_0000, 0x4_0000),
        tail(0x20_0000),
    ];
    assert_eq!(
        longest_tail(there.into_iter(), ask, ask + 1),
        Some(tail(0x8_0000))
    );
    let (start, bytes) = tail(0x8_0000);
    assert!(start <= ask && start + bytes == end);
    // The whole cell's window is the longest tail of all.
    let with_whole = [(cell, WINDOW), tail(0x8_0000)];
    assert_eq!(
        longest_tail(with_whole.into_iter(), ask, ask + 1),
        Some((cell, WINDOW))
    );
}

#[test]
fn bounded_windows_default_to_4_mib_for_alias_coherence() {
    let g = window_grid(None);
    // Match unsized root windows so same-cell bindings share one copy.
    assert_eq!(g, WINDOW);
    // Ending exactly on a boundary does not retain the next cell.
    assert_eq!(window_of(g - 16, g, g), (0, g));
    assert_eq!(window_of(g - 16, g + 1, g), (0, 2 * g));
    assert_eq!(window_of(g, g + 16, g), (g, g));
}

#[test]
fn explicit_window_settings_keep_their_grids() {
    use std::ffi::OsStr;
    for (value, expected) in [
        ("64", 64 << 10),
        ("128", 128 << 10),
        ("256", 256 << 10),
        ("512", 512 << 10),
        ("1024", 1 << 20),
        ("2048", 2 << 20),
        ("4096", WINDOW),
        (" 256 ", 256 << 10),
    ] {
        assert_eq!(window_grid(Some(OsStr::new(value))), expected, "{value:?}");
    }
    for value in [
        "",
        " ",
        "0",
        "32",
        "100",
        "8192",
        "-1",
        "invalid",
        "18446744073709551616",
    ] {
        assert_eq!(window_grid(Some(OsStr::new(value))), WINDOW, "{value:?}");
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStringExt;
        let invalid_unicode = std::ffi::OsString::from_wide(&[0xD800]);
        assert_eq!(window_grid(Some(invalid_unicode.as_os_str())), WINDOW);
    }
}

/// The setting takes powers of two from 64 KiB to 4 MiB; anything else
/// leaves the grid as it was.
#[test]
fn the_grid_is_a_power_of_two_or_the_default() {
    assert_eq!(grid(None), WINDOW);
    assert_eq!(grid(Some(4096)), WINDOW);
    assert_eq!(grid(Some(1024)), 1 << 20);
    assert_eq!(grid(Some(256)), 256 << 10);
    assert_eq!(grid(Some(64)), 64 << 10);
    for bad in [0, 32, 100, 1000, 8192] {
        assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
    }
}

/// A window holds its ask and is cut on the grid; on the fixed 4 MiB grid
/// it is the window there always was.
#[test]
fn windows_hold_their_ask_on_the_grid() {
    let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
    assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
    assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
    assert_eq!(
        window_of(address, end, 256 << 10),
        (0xd_1234_0000, 256 << 10)
    );
    // An ask across a grid line takes both cells.
    let end = address + 0x4_0000;
    assert_eq!(
        window_of(address, end, 256 << 10),
        (0xd_1234_0000, 512 << 10)
    );
    for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
        let (start, len) = window_of(address, end, g);
        assert!(start <= address && start + len >= end);
        assert!(start % g == 0 && len % g == 0);
    }
}
