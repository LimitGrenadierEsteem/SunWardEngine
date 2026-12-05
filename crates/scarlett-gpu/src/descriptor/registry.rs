//! Descriptor object registry; preserves the existing record format and lock protocol.
use super::{
    View,
    generation::{VIEW_EPOCH, ViewToken, new_view_token, resource_cache_mode},
};
use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource) and samplers (as many as
/// there are sampler states). Placed views use a separate shape registry.
/// `SCARLETT_VIEW_INLINE=0`: every view is an entry, as before.
#[derive(Default)]
pub(super) struct Views {
    /// Each entry's view, generation and live flag.
    pub(super) list: Vec<(View, u32, bool, Option<ViewToken>)>,
    pub(super) index: HashMap<View, u32>,
    /// Entries naming each resource.
    pub(super) by_resource: HashMap<usize, Vec<u32>>,
    pub(super) free: Vec<u32>,
}

/// Readers share this lock. New entries and resource release take it
/// exclusively to update the table, lookup index and resource index together.
pub(super) static VIEWS: LazyLock<RwLock<Views>> = LazyLock::new(RwLock::default);
impl Views {
    /// The record words of `view` as a table entry, if it has one.
    pub(super) fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    pub(super) fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        self.list[i as usize].2 = true;
                        self.list[i as usize].3 = new_view_token();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1, true, new_view_token()));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }

    /// Resolve only live records of exactly the supplied generation.
    pub(super) fn live_entry(
        &self,
        i: u32,
        generation: u32,
    ) -> Option<(&View, &Option<ViewToken>)> {
        let (view, current, live, token) = self.list.get(i as usize)?;
        (*live && *current == generation).then_some((view, token))
    }

    /// Revoke tokens under the registry write guard before reusing entries.
    pub(super) fn forget_resource(&mut self, resource: usize) {
        let Some(entries) = self.by_resource.remove(&resource) else {
            return;
        };
        let Self {
            list, index, free, ..
        } = self;
        for i in entries {
            let (view, generation, live, token) = &mut list[i as usize];
            // A counter-resource reverse index may contain stale IDs.
            if !*live || index.get(view) != Some(&i) || !view.resources().contains(&resource) {
                continue;
            }
            if let Some(token) = token.take() {
                token.store(false, std::sync::atomic::Ordering::Release);
            }
            index.remove(view);
            *generation = ((*generation + 1) & super::GENERATIONS).max(1);
            *live = false;
            free.push(i);
        }
    }
}

pub(super) fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    let guard = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    if resource_cache_mode() == 2 {
        VIEW_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    guard
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_of_counter_does_not_invalidate_reused_slot() {
        let mut views = Views::default();
        let [i, g] = views.entry(View::Unordered(1, 2, None));
        let [j, h] = views.entry(View::Shader(3, None));
        let token = views.live_entry(i, g).unwrap().1.clone();
        views.forget_resource(1);
        assert!(views.live_entry(i, g).is_none());
        if let Some(t) = token {
            assert!(!t.load(std::sync::atomic::Ordering::Acquire));
        }
        let [next, new_gen] = views.entry(View::Shader(4, None));
        assert_eq!(next, i);
        assert_ne!(g, new_gen);
        views.forget_resource(2);
        assert_eq!(
            views.live_entry(next, new_gen).unwrap().0,
            &View::Shader(4, None)
        );
        assert_eq!(views.live_entry(j, h).unwrap().0, &View::Shader(3, None));
        views.forget_resource(4);
        views.forget_resource(3);
        assert_eq!(views.free.len(), 2);
        assert!(views.index.is_empty());
    }
    #[test]
    fn duplicate_resource_and_live_generation_are_checked() {
        let mut views = Views::default();
        let view = View::Unordered(5, 5, None);
        let [i, g] = views.entry(view.clone());
        assert_eq!(views.entry(view.clone()), [i, g]);
        assert_eq!(views.live_entry(i, g).unwrap().0, &view);
        views.forget_resource(5);
        assert_eq!(views.free, [i]);
        assert!(views.live_entry(i, g).is_none());
        assert!(views.live_entry(i, g + 1).is_none());
        assert!(views.live_entry(u32::MAX, g).is_none());
    }
}
