//! Convert memory notices to texture queue work without per-range allocations.
use super::*;

enum Affected<'a> {
    Remapped(&'a [(u64, u64)]),
    Written(&'a [(u64, u64)]),
    Starts(&'a [u64]),
    Short(&'a std::collections::BTreeSet<u64>),
}

impl HostHeap {
    fn affected_slots(&self, affected: Affected<'_>, frame: u64) -> Vec<u32> {
        let mut slots: Vec<_> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            match affected {
                Affected::Remapped(ranges) => ranges
                    .iter()
                    .flat_map(|&(start, end)| placed.slots_overlapping(start, end, false))
                    .collect(),
                Affected::Written(ranges) => ranges
                    .iter()
                    .flat_map(|&(start, end)| placed.slots_overlapping(start, end, true))
                    .collect(),
                Affected::Starts(starts) => starts
                    .iter()
                    .flat_map(|&start| placed.slots_at_iter(start))
                    .collect(),
                Affected::Short(starts) => starts
                    .iter()
                    .flat_map(|&start| placed.slots_at_iter(start))
                    .collect(),
            }
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        slots
    }

    /// Check uploaded state and requeue in one queue acquisition. A slot
    /// still waiting for its initial upload keeps its original write token.
    fn wake_slots(
        &self,
        slots: &[u32],
        frame: u64,
        due: Option<u64>,
        uploaded_only: bool,
    ) -> usize {
        if slots.is_empty() {
            return 0;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.wake_slots(slots, frame, due, uploaded_only)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// Every heap consumes history independently. Eviction requires a
    /// conservative rescan for lagging consumers.
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut cursor = self.remap_cursor.lock().unwrap_or_else(|e| e.into_inner());
        let (next, mut ranges) = REMAPPED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot(*cursor);
        if ranges.is_empty() {
            *cursor = next;
            return 0;
        }
        join(&mut ranges);
        let slots = self.affected_slots(Affected::Remapped(&ranges), frame);
        self.wake_slots(&slots, frame, Some(frame + 1), false);
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        *cursor = next;
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let slots = self.affected_slots(Affected::Short(&starts), frame);
        self.wake_slots(&slots, frame, Some(frame + 1), false);
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `SCARLETT_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    pub(in crate::descriptor::host) fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges =
            std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let slots = self.affected_slots(Affected::Written(&ranges), frame);
        self.wake_slots(&slots, frame, Some(frame), true)
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    pub(in crate::descriptor::host) fn slots_written_under(
        &self,
        ranges: &[(u64, u64)],
        frame: u64,
        due: bool,
    ) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let slots = self.affected_slots(Affected::Written(ranges), frame);
        let held = slots.len();
        let uploaded = self.wake_slots(&slots, frame, due.then(|| frame + PAGE_WRITE_AFTER), true);
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(uploaded as u64, Relaxed);
        [held, uploaded, if due { uploaded } else { 0 }]
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let slots = self.affected_slots(Affected::Starts(&starts), frame);
        self.wake_slots(&slots, frame, Some(frame + 1), false);
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;
}
