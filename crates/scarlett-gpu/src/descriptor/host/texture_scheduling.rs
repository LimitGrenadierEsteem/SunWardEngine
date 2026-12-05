//! texture scheduling for HostHeap.
use super::*;
mod notices;

// Small queues avoid partition overhead. The default only selects the
// bounded sort when the candidate set is at least four times the budget.
fn use_partition(override_mode: Option<bool>, candidates: usize, max: usize) -> bool {
    override_mode.unwrap_or_else(|| max != 0 && candidates / max >= 4)
}
fn partition_for(candidates: usize, max: usize) -> bool {
    static PARTITION: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let mode = *PARTITION.get_or_init(|| {
        match std::env::var("SCARLETT_TEXTURE_QUEUE_PARTITION").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        }
    });
    use_partition(mode, candidates, max)
}

#[cfg(test)]
#[test]
fn automatic_partition_only_for_large_candidate_sets() {
    assert!(!use_partition(None, 11184, 4096));
    assert!(!use_partition(None, 16383, 4096));
    assert!(use_partition(None, 16384, 4096));
    assert!(use_partition(None, 40000, 4096));
    assert!(!use_partition(None, usize::MAX, 0));
    assert!(!use_partition(Some(false), 40000, 4096));
    assert!(use_partition(Some(true), 4096, 4096));
}

impl HostHeap {
    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in service order, and the queue's counts.
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let _texture_span = (max != 0).then(|| crate::texture::tex_span(16, 0));
        let mut span = crate::timeline::span("textures.queue_wait");
        let (due, census) = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            span.next("textures.queue_hold");
            textures.snapshot(frame, max != 0)
        };
        span.next("textures.queue_order");
        let partition = partition_for(due.count(), max);
        (due.ordered(max, partition), census)
    }

    /// Two bake horizons, one queue acquisition and scan.
    pub(crate) fn texture_slots_due_pair(
        &self,
        frame: u64,
        ahead: u64,
        max: usize,
    ) -> (Vec<(u32, u64)>, Vec<(u32, u64)>, [u64; 5]) {
        let _texture_span = crate::texture::tex_span(16, 0);
        let (current, additional, census) = {
            let _phase = crate::slow_profile::scope(
                "texture_heap",
                "queue_pair_snapshot",
                max as u64,
                "slots",
            );
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            textures.snapshot_pair(frame, ahead)
        };
        let _phase =
            crate::slow_profile::scope("texture_heap", "queue_pair_order", max as u64, "slots");
        let current_partition = partition_for(current.count(), max);
        let future_partition =
            partition_for(current.count().saturating_add(additional.count()), max);
        let (current, future) =
            current.ordered_pair(additional, max, current_partition, future_partition);
        (current, future, census)
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self
            .textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| {
            !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        };
        let remapped = {
            let cursor = self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
            REMAPPED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending(*cursor)
        };
        (
            writes,
            remapped || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN),
        )
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let mut due: Vec<_> = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            textures
                .entries
                .iter()
                .filter(|w| w.due <= frame)
                .map(|w| (w.index, w.uploaded()))
                .collect()
        };
        due.sort_unstable_by_key(|&(index, _)| index);
        due
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// Upload state for a selected slot, or `None` after removal or a rewrite.
    pub(crate) fn texture_slot_upload_state(
        &self,
        index: u32,
        write: u64,
    ) -> Option<(Option<CheckedTexture>, u64)> {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .upload_state(index, write)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    pub(crate) fn texture_slot_probe_pending(&self, index: u32, write: u64, frame: u64) {
        if let Ok(mut textures) = self.textures.try_lock() {
            textures.defer_probe(index, write, frame);
        }
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .room(frame)
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_guest(index).is_some()
    }

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<(u64, u32)> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts
                .iter()
                .flat_map(|&start| placed.slots_at_iter(start).map(move |slot| (start, slot)))
                .collect()
        };
        let mut remade = 0;
        let mut retry = Vec::new();
        for (start, slot) in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if self.publish_guest(slot, view_stride_word(&view), |physical| {
                let kept = make(&view, self.at(physical)?)?;
                self.put(physical);
                self.clear_twin(physical);
                Some(kept)
            }) {
                self.quick_is(slot, key);
                remade += 1;
            } else {
                self.quick_is(slot, 0);
                retry.push(start);
            }
        }
        if !retry.is_empty() {
            retry.sort_unstable();
            retry.dedup();
            RESHOWN
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(retry);
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`SCARLETT_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("SCARLETT_TEXTURE_AWAY_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => {
                    return false;
                }
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        let key = record_key(handle);
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }
}
