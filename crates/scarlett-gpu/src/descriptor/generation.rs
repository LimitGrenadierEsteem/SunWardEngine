//! Descriptor lifetime tokens and generation-aware thread-local cache.
use super::{View, cache_count, registry::views_read};

// Legacy coarse cache mode retained for A/B. Precise mode uses a distinct
// immutable-lifetime token for each live entry, revoked before freeing it.
pub(super) static VIEW_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

const RESOURCE_CACHE_SLOTS: usize = 32;
pub(super) type ViewToken = std::sync::Arc<std::sync::atomic::AtomicBool>;

// 0: off; 1: precise per-entry token; 2: V5.2 global epoch (A/B only).
pub(super) fn resource_cache_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("SCARLETT_RESOURCE_VIEW_CACHE").as_deref() {
            Ok("1") => 1,
            Ok("epoch") => 2,
            _ => 0,
        },
    )
}
pub(super) fn new_view_token() -> Option<ViewToken> {
    (resource_cache_mode() == 1)
        .then(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)))
}

pub(super) enum Validity {
    Token(ViewToken),
    Epoch(u64),
}
impl Validity {
    pub(super) fn valid(&self) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        match self {
            Self::Token(token) => token.load(Acquire),
            Self::Epoch(at) => *at == VIEW_EPOCH.load(Acquire),
        }
    }
}
type ResourceCache = [std::cell::RefCell<Option<(u32, u32, Validity, View)>>; RESOURCE_CACHE_SLOTS];

pub(super) fn resource_uncached(i: u32, generation: u32) -> Option<(Validity, View)> {
    let views = views_read();
    let (view, token) = views.live_entry(i, generation)?;
    let validity = match token {
        Some(token) => Validity::Token(token.clone()),
        None => Validity::Epoch(VIEW_EPOCH.load(std::sync::atomic::Ordering::Acquire)),
    };
    Some((validity, view.clone()))
}

/// Only resolve the view when a validity token will not be cached.
fn resource_direct(i: u32, generation: u32) -> Option<View> {
    let views = views_read();
    views
        .live_entry(i, generation)
        .map(|(view, _)| view.clone())
}

pub(super) fn resource_cached(i: u32, generation: u32) -> Option<View> {
    if resource_cache_mode() == 0 {
        return resource_direct(i, generation);
    }
    thread_local! {
        static CACHE: ResourceCache = const { [const { std::cell::RefCell::new(None) }; RESOURCE_CACHE_SLOTS] };
    }
    CACHE
        .try_with(|cache| {
            let slot = &cache[i as usize % RESOURCE_CACHE_SLOTS];
            if let Some((key, cached_generation, validity, view)) = &*slot.borrow()
                && (*key, *cached_generation) == (i, generation)
                && validity.valid()
            {
                cache_count(2);
                return Some(view.clone());
            }
            cache_count(3);
            let (at, view) = resource_uncached(i, generation)?;
            *slot.borrow_mut() = Some((i, generation, at, view.clone()));
            Some(view)
        })
        .unwrap_or_else(|_| resource_direct(i, generation))
}
