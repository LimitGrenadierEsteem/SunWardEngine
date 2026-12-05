//! Bounded, opt-in per-shader dispatch shape logging.
use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

const LIMIT: usize = 400;
type Shape = ([u32; 3], u32);
#[derive(Default)]
struct Seen {
    shapes: HashMap<String, HashSet<Shape>>,
    len: usize,
}
impl Seen {
    fn insert(&mut self, hash: &str, shape: Shape) -> bool {
        if self.len >= LIMIT {
            return false;
        }
        let inserted = if let Some(shapes) = self.shapes.get_mut(hash) {
            shapes.insert(shape)
        } else {
            self.shapes.insert(hash.to_owned(), HashSet::from([shape]));
            true
        };
        self.len += usize::from(inserted);
        inserted
    }
}
pub(super) fn note(p: &HostPipeline, [x, y, z]: [u32; 3], flags: u32, builder: bool) {
    static WANT: OnceLock<Vec<String>> = OnceLock::new();
    static SEEN: OnceLock<Mutex<Seen>> = OnceLock::new();
    static FULL: AtomicBool = AtomicBool::new(false);
    if FULL.load(Ordering::Relaxed) {
        return;
    }
    let want = WANT.get_or_init(|| {
        std::env::var("SCARLETT_DISPATCH_LOG")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()
    });
    if want.is_empty() {
        return;
    }
    let Some(stage) = p.stages.first() else {
        return;
    };
    let hash = &stage.shader.hash;
    if !want.iter().any(|w| hash.starts_with(w.as_str())) {
        return;
    }
    let inserted = {
        let mut seen = SEEN
            .get_or_init(|| Mutex::new(Seen::default()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let inserted = seen.insert(hash, ([x, y, z], flags));
        if seen.len >= LIMIT {
            FULL.store(true, Ordering::Relaxed);
        }
        inserted
    };
    // Trace formatting and the subscriber's own locks are not under SEEN.
    if inserted {
        let threads = stage.translated().threads;
        tracing::info!(
            "dispatch of {hash}: {x}x{y}x{z} (flags {flags:#x}, group {threads:?}), program {:?}, ambient role {:?}, builder {}",
            p.name,
            stage.shader.ambient,
            builder
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn log_registry_deduplicates_shape_and_flags_and_stops_at_limit() {
        let mut seen = Seen::default();
        for n in 0..LIMIT {
            let shape = ([n as u32, 1, 1], (n % 2) as u32);
            assert!(seen.insert("abc", shape));
            assert!(!seen.insert("abc", shape));
        }
        assert_eq!(seen.len, LIMIT);
        assert_eq!(seen.shapes.len(), 1);
        assert!(!seen.insert("def", ([1, 1, 1], 0)));
        let mut seen = Seen::default();
        assert!(seen.insert("abc", ([1, 1, 1], 0)));
        assert!(seen.insert("abc", ([1, 1, 1], 1)));
        assert!(seen.insert("def", ([1, 1, 1], 0)));
    }
}
