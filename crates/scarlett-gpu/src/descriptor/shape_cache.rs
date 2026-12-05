//! shape cache.
use super::*;

// Shapes are append-only, never freed or reused. Cache immutable values,
// not resource views whose generations may change in forget().
pub(super) const SHAPE_CACHE_SLOTS: usize = 16;
pub(super) static CACHE_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
pub(super) fn cache_count(index: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| {
        scarlett_core::logging::profile_enabled("SCARLETT_DESCRIPTOR_CACHE_STATS", false)
    }) {
        CACHE_COUNTS[index].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn cache_counts() -> [u64; 4] {
    CACHE_COUNTS
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}
pub(super) type ShapeCache = [std::cell::Cell<Option<(usize, Shape)>>; SHAPE_CACHE_SLOTS];

pub(super) fn cached_shape(
    cache: &ShapeCache,
    index: usize,
    get: impl FnOnce(usize) -> Option<Shape>,
) -> Option<Shape> {
    let slot = &cache[index % SHAPE_CACHE_SLOTS];
    if let Some((key, shape)) = slot.get()
        && key == index
    {
        cache_count(0);
        return Some(shape);
    }
    cache_count(1);
    let shape = get(index)?;
    slot.set(Some((index, shape)));
    Some(shape)
}

pub(super) fn placed_cached(i: u32, generation: u32) -> Option<View> {
    let bits = payload(i, generation);
    let address = bits & ((1 << PLACED_ADDRESS_BITS) - 1);
    let index = (bits >> PLACED_ADDRESS_BITS) as usize;
    thread_local! {
        static CACHE: ShapeCache = const { [const { std::cell::Cell::new(None) }; SHAPE_CACHE_SLOTS] };
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let lookup = |index| shapes_read().list.get(index).copied();
    let shape =
        if *ON.get_or_init(|| std::env::var_os("SCARLETT_SHAPE_CACHE").is_some_and(|v| v == "1")) {
            CACHE
                .try_with(|cache| cached_shape(cache, index, lookup))
                .unwrap_or_else(|_| lookup(index))?
        } else {
            lookup(index)?
        };
    Some(placed_from_shape(shape, address))
}

pub(super) fn placed_from_shape((unordered, resource, rest): Shape, address: u64) -> View {
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
pub(super) fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => resource_cached(i, generation),
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => placed_cached(i, generation),
        _ => None,
    }
}
