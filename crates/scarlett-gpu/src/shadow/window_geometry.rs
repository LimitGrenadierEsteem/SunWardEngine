//! window geometry.
use super::*;

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// An ask without a length keeps this 4 MiB cell: a root view may read
/// from its address to the cell's end. Bounded asks use [`window`].
pub(super) const WINDOW: u64 = 4 << 20;
pub(super) const DEFAULT_BOUNDED_WINDOW: u64 = WINDOW;

/// The grid for asks with a length, in bytes: 4 MiB unless explicitly
/// configured. Matching unsized root windows keeps bounded and unsized
/// asks within one cell on the same copy. Smaller grids can split aliases:
/// a GPU write to one copy is not propagated to another inside a submission.
/// Explicit `SCARLETT_WINDOW_KB` values keep their previous semantics.
pub(super) fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| window_grid(std::env::var_os("SCARLETT_WINDOW_KB").as_deref()))
}

/// Absence, malformed, empty, or non-Unicode explicit settings select
/// the 4 MiB default. Valid explicit settings retain their existing grids.
pub(super) fn window_grid(value: Option<&std::ffi::OsStr>) -> u64 {
    value.map_or(DEFAULT_BOUNDED_WINDOW, |value| {
        grid(value.to_str().and_then(|v| v.trim().parse::<u64>().ok()))
    })
}

/// The window grid in bytes for an explicit setting in KiB: a power of
/// two from 64 KiB to 4 MiB, with the legacy 4 MiB fallback otherwise.
pub(super) fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
pub(super) fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `SCARLETT_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `SCARLETT_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
pub(super) fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
pub(super) const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
pub(super) fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
pub(super) fn holder(
    windows: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| {
            start <= address && start.checked_add(bytes).is_some_and(|stop| stop >= end)
        })
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

// Search only on a miss. Full containment is mandatory; descriptor
// lookups and unknown-length root views never use it. The published maximum
// extent gives a complete, geometrically bounded search even if many
// shorter windows are closer to the requested address.
fn older_holder_bounded<V>(
    map: &BTreeMap<(u64, u64), V>,
    cell: u64,
    address: u64,
    end: u64,
    max_span: u64,
) -> Option<(u64, u64)> {
    let lower = end.saturating_sub(max_span);
    if end <= address || lower >= cell { return None; }
    holder(
        map.range((lower, 0)..(cell, 0)).map(|(k, _)| *k),
        address, end,
    )
}

pub(super) fn older_holder<V>(
    map: &BTreeMap<(u64, u64), V>,
    cell: u64,
    address: u64,
    end: u64,
) -> Option<(u64, u64)> {
    // Fixtures may have their own map instead of the production LOOSE map.
    #[cfg(test)]
    let max_span = map.keys().map(|k| k.1).max().unwrap_or(0);
    #[cfg(not(test))]
    let max_span = max_loose_span();
    older_holder_bounded(map, cell, address, end, max_span)
}

#[cfg(test)]
#[test]
fn old_large_window_survives_many_nearer_noncovering_windows() {
    let mut map = BTreeMap::new();
    let large = (0, 4 * WINDOW);
    map.insert(large, ());
    for i in 0..512 {
        map.insert((WINDOW + i * 4096, 4096), ());
    }
    assert_eq!(older_holder_bounded(&map, 2 * WINDOW, 2 * WINDOW, 3 * WINDOW, 4 * WINDOW), Some(large));
    assert_eq!(older_holder_bounded(&map, 2 * WINDOW, 2 * WINDOW, 4 * WINDOW + 1, 4 * WINDOW), None);
}

#[cfg(test)]
#[test]
pub(super) fn reuse_across_cells_requires_full_containment() {
    let mut map = BTreeMap::new();
    map.insert((0, 2 * WINDOW), ());
    map.insert((WINDOW, 2 * WINDOW), ());
    assert_eq!(
        older_holder(&map, WINDOW, WINDOW + 16, 2 * WINDOW),
        Some((0, 2 * WINDOW))
    );
    assert_eq!(
        older_holder(&map, WINDOW, WINDOW + 16, 2 * WINDOW + 1),
        None
    );
    assert_eq!(
        older_holder(&map, 2 * WINDOW, 2 * WINDOW + 16, 3 * WINDOW),
        Some((WINDOW, 2 * WINDOW))
    );
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
pub(super) fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
pub(super) fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
pub(super) fn longest_tail(
    windows: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = containing(&map, address, end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}
