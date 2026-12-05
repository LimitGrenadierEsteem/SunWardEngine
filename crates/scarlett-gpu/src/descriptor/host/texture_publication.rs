//! texture publication for HostHeap.
use super::*;
mod ready;

impl HostHeap {
    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if index >= self.count {
            return;
        }
        self.flip(list, index, handle, record_key(handle), None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(
        &self,
        list: &crate::host::HostList,
        index: u32,
        handle: u64,
    ) {
        if let Some(key) = self.show_later(index, handle) {
            self.flip(list, index, handle, key, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. Returns the exact record key used, or None if unchanged.
    pub(super) fn show_later(&self, index: u32, handle: u64) -> Option<u64> {
        self.show_later_impl(index, handle, false)
    }

    fn show_later_impl(&self, index: u32, handle: u64, retry: bool) -> Option<u64> {
        use std::sync::atomic::Ordering::Relaxed;
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return None;
        };
        let (stale, published) = {
            let _made = self.made.lock(index);
            if retry && !self.guest_failed(index) {
                return None;
            }
            let Some(shown) = self.made.get(index) else {
                return None;
            };
            if shown == key {
                return None;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| {
                kin(&old, &view).kept_with_room(keep_shown(), crate::resource::room_lately)
            });
            let published = if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                let mut neutral = false;
                let published = self.publish_guest(index, 0, |physical| {
                    let kept = neutral_for(&view, self.at(physical)?);
                    neutral = kept.is_some();
                    self.put(physical);
                    self.clear_twin(physical);
                    Some(kept)
                });
                self.quick_is(index, 0);
                if published {
                    self.made.set(index, 0);
                    LATE[3].fetch_add(u64::from(neutral), Relaxed);
                }
                published
            } else {
                true
            };
            (stale, published)
        };
        self.unmake_stale(index, stale);
        published.then_some(key)
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(
        &self,
        job: &crate::texture::ahead::Job,
        index: u32,
        handle: u64,
    ) {
        let Some(key) = self.show_later(index, handle) else {
            return;
        };
        let heap = self.id;
        let late = Some(crate::frame::current());
        let ready = self.ready_flips.clone();
        job.then(move || {
            let flip = Flip {
                after: 0,
                heap,
                index,
                handle,
                key,
                late,
            };
            ready.push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.mirror_after_impl(list, index, handle, false);
    }

    /// Keep upload ordering when a failed descriptor is retried before a
    /// bindless mapping is captured. Only the record-key cache is bypassed.
    pub(super) fn mirror_after_impl(
        &self,
        list: &crate::host::HostList,
        index: u32,
        handle: u64,
        retry: bool,
    ) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = crate::descriptor::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This)
                .is_some_and(|copy| crate::pool::fresh(&copy.texture))
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            if retry {
                if let Some(key) = self.show_later_impl(index, handle, true) {
                    self.flip(list, index, handle, key, Some(crate::frame::current()));
                }
            } else {
                self.texture_slot_show_after(list, index, handle);
            }
            return;
        }
        self.mirror_impl(index, handle, true, retry);
    }

    pub(super) fn flip(
        &self,
        list: &crate::host::HostList,
        index: u32,
        handle: u64,
        key: u64,
        late: Option<u64>,
    ) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        if key == 0 || index >= self.count {
            return;
        }
        let heap = self.id;
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip {
                    after: 0,
                    heap,
                    index,
                    handle,
                    key,
                    late,
                },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        let ready = self.ready_flips.clone();
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            ready.push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = self.id;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        if self.ready_flips.needs_settle(finished) {
            return true;
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Bounded read-only snapshot for speculative CPU preparation.
    /// The actual promotion still rechecks the original pending entries.
    pub(crate) fn peek_bake_inputs(&self) -> [Option<(u64, u64)>; 8] {
        let mut result = [None; 8];
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return result;
        }
        let Ok(pending) = PENDING_LIST_FLIPS.try_lock() else {
            return result;
        };
        let mut n = 0;
        for p in pending.iter().take(128).filter(|p| p.flip.heap == self.id) {
            let pair = (p.flip.handle, p.flip.key);
            if result[..n].contains(&Some(pair)) {
                continue;
            }
            result[n] = Some(pair);
            n += 1;
            if n == result.len() {
                break;
            }
        }
        result
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = self.id;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let mine = pending.take_heap(own);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0)
            .then(|| view_at(key as u32, (key >> 32) as u32))
            .flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if self.publish_guest(index, view_stride_word(&view), |physical| {
                let kept = make(&view, self.at(physical)?)?;
                self.put(physical);
                self.clear_twin(physical);
                Some(kept)
            }) {
                self.quick_is(index, 0);
                self.made.set(index, key);
                (true, stale)
            } else {
                self.quick_is(index, 0);
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }
}
