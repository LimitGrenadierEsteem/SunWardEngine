//! Publish completed uploads after their fence and record-key checks.
use super::*;
impl HostHeap {
    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready = self.ready_flips.take_ready(finished);
        let mut flipped = 0;
        let mut late_flipped = 0;
        let mut retry = Vec::new();
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) =
                (f.key != 0 && record_key(f.handle) == f.key, there, view)
            else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            if self.publish_guest(f.index, view_stride_word(&view), |physical| {
                let kept = make(&view, self.at(physical)?)?;
                self.put(physical);
                self.clear_twin(physical);
                Some(kept)
            }) {
                #[cfg(feature = "diagnostics")]
                note_before(
                    f.index,
                    shown,
                    if f.late.is_some() {
                        "shown after its upload"
                    } else {
                        "flip"
                    },
                );
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (SCARLETT_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            } else {
                self.quick_is(f.index, 0);
                // A snapshot may still pin the last free physical slot.
                // Keep the deferred publication pending until retirement;
                // its record key will be checked again before the retry.
                retry.push(f);
            }
        }
        self.ready_flips.retry(retry);
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }
}
