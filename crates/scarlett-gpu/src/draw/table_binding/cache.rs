//! Refresh previously allocated table contents while retaining recording ownership.
use super::*;

impl State {
    pub(super) fn cached_table(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        group: &table_plan::TableGroup,
        table: u64,
        key: &(u64, u64, u32, u64),
        constant: bool,
        selected: &[u32],
        profile: crate::prep_profile::Counters,
    ) -> Option<u32> {
        if let Some(known) = self.fresh_tables.get_mut(key) {
            profile.add(PrepCounter::TableCacheHits, 1);
            let first = known.first;
            if constant {
                // No indexed/non-CBV reads to refresh, irrespective of reader epoch.
                profile.add(PrepCounter::TableCbvFastHits, 1);
                return Some(first * 32);
            }
            let reader = (
                std::ptr::from_ref(plan) as usize,
                plan.direct.len(),
                STORES.get(),
                TESTED_DEPTH.get().0,
            );
            // This reader had it brought up to date, and nothing in the
            // list changed since: nothing to do again.
            let once = ready_once() && selected.is_empty() && !group.has_uav;
            if once
                && known.epoch == list.epoch()
                && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
            {
                if *depth {
                    TESTED_DEPTH.set((reader.3, true));
                }
                profile.add(PrepCounter::TableReadyHits, 1);
                return Some(first * 32);
            }
            let _refresh = profile.span(PrepScope::RecordTableCacheRefresh);
            let depth_before = TESTED_DEPTH.get();
            TESTED_DEPTH.set((depth_before.0, false));
            for u in group.entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                if let Some(view) = crate::descriptor::view(handle) {
                    readable(list, u.kind, &view);
                }
            }
            for &k in selected {
                if group.entry(k).is_some() {
                    continue;
                }
                let handle = table + u64::from(k) * 32;
                if let Some(view) = crate::descriptor::view(handle)
                    && let Some(kind) = view_kind(&view)
                {
                    readable(list, kind, &view);
                }
            }
            let depth = TESTED_DEPTH.get().1;
            TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
            if once && let Some(known) = self.fresh_tables.get_mut(key) {
                // (The epoch as it is now: what this changed itself it
                // need not do again.)
                let epoch = list.epoch();
                if known.epoch != epoch {
                    known.epoch = epoch;
                    known.ready.clear();
                }
                if known.ready.len() < 16 {
                    known.ready.push((reader, depth));
                }
            }
            return Some(first * 32);
        }
        None
    }
}
