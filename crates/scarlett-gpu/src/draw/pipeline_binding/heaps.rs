//! Native heap binding and guest-record synchronization.
use super::*;
impl State {
    pub(super) fn bind_heaps(&mut self, list: &HostList, p: &HostPipeline) {
        let l = &list.list;
        let profile = crate::prep_profile::counters();
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        let heaps_phase = profile.span(PrepScope::BindHeaps);
        if self.heaps[0] == 0
            && p.binding.needs_view_heap
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host_lease() {
                    list.keep_descriptor_heap(host_heap);
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let objs = [
                view_heap.as_ref().map_or(0, |h| h.as_raw() as usize),
                sampler_heap.as_ref().map_or(0, |h| h.as_raw() as usize),
            ];
            // Title heaps that come to the host heaps the list already has
            // (a title heap without a host one, the fallbacks): setting them
            // again would only clear the root signature and its bindings,
            // which every draw sets again.
            if !(self.host_heaps_set && same_host_heaps() && objs == self.host_heap_objs) {
                // D3D12 accepts at most one view heap and one sampler heap.
                // Keep the COM objects alive exactly as before, without a Vec.
                let mut heaps = [None, None];
                let mut n = 0;
                for h in [view_heap, sampler_heap].into_iter().flatten() {
                    list.keep(&h);
                    heaps[n] = Some(h);
                    n += 1;
                }
                if n != 0 {
                    // SAFETY: an open list and shader-visible heaps.
                    unsafe { l.SetDescriptorHeaps(&heaps[..n]) };
                }
                self.host_heap_objs = objs;
                self.host_roots = [0; 2];
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
        }
        drop(heaps_phase);
    }
    /// Recording boundary shared by native acceptance and normal binding.
    /// This deliberately does not mutate any mapping captured by an earlier
    /// draw. Guest writes after recording still need a later recording.
    pub(in crate::draw) fn sync_guest_records(&self) {
        for &h in &self.heaps {
            if h == 0 {
                continue;
            }
            let heap = crate::descriptor::heap(h as This);
            if heap.samplers() {
                continue;
            }
            crate::descriptor::sync_heap_for_recording(heap);
            if let Some(host) = heap.host() {
                // Promote only uploads whose completion is already
                // confirmed. Pending/incomplete uploads keep their guard.
                host.texture_slots_flip();
            }
        }
    }
}
