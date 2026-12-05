//! descriptor mirror for HostHeap.
use super::*;

impl HostHeap {
    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_impl(index, handle, for_draw, false)
    }

    /// Retry after a failed COW publication must bypass the descriptor's
    /// record-key caches: a remake can fail without changing that key.
    /// Recheck failure under `Made` so another recorder's successful retry
    /// does not cause an unnecessary second COW allocation.
    pub(super) fn mirror_impl(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        retry: bool,
    ) -> Option<View> {
        if index >= self.count {
            // Validate the guest namespace before reading its record.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the guest descriptor heap"
                );
            }
            return None;
        }
        self.observe_title_slot(index);
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if !retry
            && tag == VIEW_TAG
            && quick_mirror()
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        let held = self.made.lock(index);
        if retry && !self.guest_failed(index) {
            // The request was captured before another writer recovered.
            // In particular, do not overwrite a newly published stand-in
            // whose texture upload is still deferred.
            return (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        }
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 || self.is_virtualized() {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.clear_guest(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if shown != key || retry {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer(index, Some(&view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw {
                None
            } else {
                view.waiting_texture()
            };
            if let Some(texture) = waiting {
                crate::descriptor::wait_for(texture, handle);
            }
            let later = !for_draw && empty_placed_view(&view).is_none() && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept_with_room(keep_shown(), crate::resource::room_lately);
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            let published = if later && self.is_virtualized() {
                self.clear_guest(index);
                true
            } else {
                self.publish_guest(index, view_stride_word(&view), |physical| {
                    let mut extent = [0; 2];
                    let kept = if later {
                        None
                    } else {
                        make_guest_view(&view, self.at(physical)?, self.twin(physical), &mut extent)
                    };
                    if kept.is_none() {
                        // A native buffer requested for execution is not an
                        // intentional null descriptor. Keep publication
                        // pending and use the existing failed-guest retry.
                        let real_texture = matches!(&view,
                            View::Shader(resource, _) | View::Unordered(resource, _, _) if *resource != 0);
                        if !later && (view.is_buffer() || empty_placed_view(&view).is_some() || explicit_null_buffer(&view) || explicit_null_texture(&view)
                            || (self.is_virtualized() && real_texture))
                            && crate::resource::pc_native_profile::enabled()
                        {
                            // Report newly failed records, not every retry.
                            if !self.guest_failed(index) {
                                static FAILED: AtomicU64 = AtomicU64::new(0);
                                let failed = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                                if failed <= 8 || failed.is_power_of_two() {
                                    tracing::warn!(guest = index, ?view, failed,
                                        "native resource descriptor publication pending");
                                }
                            }
                            return None;
                        }
                        if self.sampler {
                            null_sampler(self.at(physical)?);
                        } else {
                            null_for(&view, self.at(physical)?);
                        }
                    }
                    self.put(physical);
                    self.twin_made(physical, kept.is_some() && twinned(&view));
                    self.write_extent(physical, if kept.is_some() { extent } else { [0; 2] });
                    Some(kept.flatten())
                })
            };
            if published {
                self.made.set(index, if later { 0 } else { key });
                self.quick_is(index, if later { 0 } else { key });
            } else {
                // A failed COW allocation must not become a cache hit.
                self.quick_is(index, 0);
            }
            drop(held);
            self.unmake_stale(index, stale);
            if !published {
                return None;
            }
        }
        Some(view)
    }

    /// Retry failed records before capturing a bindless draw's map, even
    /// when their guest bytes have not changed since the write-watch pass.
    /// The failure remains sticky until native publication succeeds (or
    /// the current guest record explicitly becomes null).
    pub(crate) fn retry_failed_guests(
        &self,
        guest: &crate::descriptor::Heap,
        list: &crate::host::HostList,
    ) {
        let Some(_round) = self.begin_guest_retry() else { return; };
        // Completed deferred uploads keep their existing publication path.
        // In-flight uploads must never become visible through this retry.
        self.texture_slots_flip();
        let mut pending = std::collections::BTreeSet::new();
        if PENDING_LIST_COUNT.load(Ordering::Acquire) != 0 {
            pending.extend(
                PENDING_LIST_FLIPS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .filter(|item| item.flip.heap == self.id)
                    .map(|item| (item.flip.index, item.flip.key)),
            );
        }
        self.ready_flips.keys_into(&mut pending);
        for (position, index) in self.failed_guest_indices().into_iter().enumerate() {
            if position % 64 == 0 && !self.guest_retry_ready() {
                break;
            }
            let Some(handle) = guest.handle(index) else {
                continue;
            };
            let key = record_key(handle);
            if pending.contains(&(index, key)) {
                continue;
            }
            if let Some(view) = crate::descriptor::view(handle) {
                let placed = placed_texture(&view);
                if let Some(View::Shader(resource, _) | View::Unordered(resource, _, _)) =
                    placed.as_ref().or(Some(&view))
                    && crate::texture::ahead::there(*resource as crate::object::This)
                {
                    continue;
                }
            }
            self.mirror_after_impl(list, index, handle, true);
        }
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    pub(super) fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_guest(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.entry(index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame {
                    "now".to_string()
                } else {
                    format!("@{}", w.due)
                },
                w.written,
                w.looks,
                textures.mapped(index),
                w.has_recheck
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1))
                .and_then(|s| s.checked_gpu_range(address, len.max(1)));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}
