//! Ordered publication of fresh dynamic descriptor tables.
use super::*;

pub(super) struct Materialization<'a> {
    pub(super) table: u64,
    pub(super) heap: &'a crate::descriptor::Heap,
    pub(super) host: &'a crate::descriptor::host::HostHeap,
    pub(super) group: &'a table_plan::TableGroup,
    pub(super) first: u32,
    pub(super) n: u32,
    pub(super) selected: &'a [u32],
    pub(super) alias_words: Option<[u32; 3]>,
}

impl State {
    pub(super) fn materialize_table(
        &mut self,
        list: &HostList,
        args: Materialization<'_>,
        profile: crate::prep_profile::Counters,
    ) -> bool {
        let Materialization {
            table,
            heap,
            host,
            group,
            first,
            n,
            selected,
            alias_words,
        } = args;
        let slot = group.slot;
        // The title's own slots of this table: what the draw reads of
        // them it brings up to date here, in the dynamic slots.
        let Some(title_span) =
            table_plan::checked_table_span(table, heap.start, host.count(), n, 32)
        else {
            return false;
        };
        let Some(last) = first.checked_add(n - 1) else {
            return false;
        };
        if host.gpu_handle(first).is_none() || host.gpu_handle(last).is_none() {
            return false;
        }
        let title_first = Some(title_span.start);
        // They are such a table's, whatever they hold. (Of a big one,
        // which may lie over slots shaders pick by index, only the ones
        // the shader names.)
        {
            let _phase = crate::slow_profile::scope(
                "table_stage",
                "mark_title_slots",
                u64::from(n),
                "slots",
            );
            if let Some(title) = title_first {
                if n <= 64 {
                    for k in 0..n {
                        host.slot_tabled(title + k);
                    }
                } else {
                    for (k, _) in group.ordered_entries().take_while(|(k, _)| *k < n) {
                        host.slot_tabled(title + k);
                    }
                }
            }
        }
        let list_views = crate::descriptor::host::list_views();
        if self.recording == 0 {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        let recording = self.recording;
        // The whole range: a shader may index past the entries its
        // used-resource list names (descriptor arrays).
        let _phase =
            crate::slow_profile::scope("table_stage", "materialize", u64::from(n), "slots");
        let mut scratch_batch = if group.has_cbv {
            table_scratch::Batch::plan(table, n)
        } else {
            None
        };
        let mut declared = group.ordered_entries().peekable();
        let mut indexed = selected.iter().copied().peekable();
        for k in 0..n {
            let used = if declared.peek().is_some_and(|(slot, _)| *slot == k) {
                declared.next().map(|(_, u)| u)
            } else {
                None
            };
            let selected_here = indexed.peek().is_some_and(|slot| *slot == k);
            if selected_here {
                let _ = indexed.next();
            }
            let index = first + k;
            // A view this list has made before: its descriptor copied,
            // and nothing more if nothing changed in the list since.
            let batch_words = if scratch_batch.is_some() {
                crate::descriptor::record_at(table + u64::from(k) * 32)
            } else {
                None
            };
            if list_views
                && alias_words.is_none()
                && let Some(words) =
                    batch_words.or_else(|| crate::descriptor::record_at(table + u64::from(k) * 32))
                && let Some(mut listed) = host.make_listed(recording, words, index)
            {
                profile.add(PrepCounter::TableListedHits, 1);
                let kind = used
                    .map(|u| u.kind)
                    .or_else(|| if selected_here { listed.kind } else { None });
                let was = (listed.ready, listed.tabled);
                if let Some(kind) = kind {
                    let tested = TESTED_DEPTH.get();
                    if kind == ResourceType::Srv
                        && listed.ready.0 == list.epoch()
                        && listed.ready.1 == tested.0
                    {
                        if listed.ready.2 {
                            TESTED_DEPTH.set((tested.0, true));
                        }
                    } else if let Some(view) =
                        crate::descriptor::host::listed_view(recording, words)
                    {
                        let _ = crate::residency::take_staging_deferred();
                        TESTED_DEPTH.set((tested.0, false));
                        readable(list, kind, &view);
                        let depth = TESTED_DEPTH.get().1;
                        TESTED_DEPTH.set((tested.0, tested.1 || depth));
                        if kind == ResourceType::Srv && !crate::residency::take_staging_deferred() {
                            listed.ready = (list.epoch(), tested.0, depth);
                        }
                    }
                }
                if let Some(title) = title_first
                    && listed.texture
                    && listed.tabled != Some((title + k, kind.is_some()))
                {
                    listed.tabled = Some((title + k, kind.is_some()));
                    host.texture_slot_tabled(title + k, kind.is_some());
                    if kind.is_some() {
                        host.mirror_after(list, title + k, table + u64::from(k) * 32);
                    }
                }
                if was != (listed.ready, listed.tabled) {
                    crate::descriptor::host::note_listed(recording, words, listed);
                }
                continue;
            }
            let view = if let Some(words) = alias_words.or(batch_words) {
                crate::descriptor::view_from_record(words)
            } else {
                crate::descriptor::view(table + u64::from(k) * 32)
            };
            match view {
                Some(View::Constant(address, size)) => {
                    if size == 0 || (address == 0 && crate::resource::pc_native_profile::enabled()) {
                        // Explicit empty/unbacked CBVs need neither an upload allocation nor a read.
                        if !host.make_at(index, &View::Constant(0, 0)) {
                            return false;
                        }
                        continue;
                    }
                    // Never queue a CPU copy from an invalid native CBV address.
                    if crate::resource::pc_native_profile::enabled()
                        && !crate::descriptor::host::native_view_address(address, u64::from(size))
                    {
                        return false;
                    }
                    let reserved = batch_words
                        .and_then(|words| scratch_batch.as_mut()?.take(list, k, words, profile));
                    let Some((buffer, gpu, to)) =
                        reserved.or_else(|| list.scratch_held(u64::from(size)))
                    else {
                        profile.add(PrepCounter::TableCbvScratchFailures, 1);
                        if crate::resource::pc_native_profile::enabled() {
                            return false;
                        }
                        host.make_null(index);
                        continue;
                    };
                    let slot = (std::ptr::from_ref(heap) as usize, index);
                    list.defer_constants(to, address as *const u8, size as usize, slot);
                    // Queued bytes: the Fill copies them at submission, not here.
                    profile.add(PrepCounter::TableCbvFillsQueued, 1);
                    profile.add(PrepCounter::TableCbvBytesQueued, u64::from(size));
                    host.constant_at(index, &buffer, gpu, size);
                    if let Some(words) = alias_words
                        && size > 0
                        && size <= 65536
                    {
                        self.last_cbv_alias = Some(table_alias::CbvAlias {
                            heap: host.id(),
                            words,
                            epoch: list.epoch(),
                            first: index,
                            address,
                            size,
                        });
                    }
                }
                Some(view) => {
                    let ready = host.make_at(index, &view);
                    let kind = used.map(|u| u.kind).or_else(|| {
                        if selected_here {
                            view_kind(&view)
                        } else {
                            None
                        }
                    });
                    if !ready && crate::resource::pc_native_profile::enabled() {
                        static REFUSED: AtomicU64 = AtomicU64::new(0);
                        let refused=REFUSED.fetch_add(1,Ordering::Relaxed)+1;
                        if refused.is_power_of_two() {
                            tracing::warn!(slot, descriptor=k, declared=used.is_some(),
                                selected=selected_here, ?view, refused,
                                "native table record could not be materialized");
                        }
                        return false;
                    }
                    if let Some(kind) = kind {
                        readable(list, kind, &view);
                    }
                    // The title's slot is a table's: out of the queue
                    // of textures picked by index if the draw read it
                    // (its texture is up to date now), and made in
                    // place as the texture pass would have made it,
                    // for a shader that picks it by index all the same.
                    if let Some(title) = title_first
                        && crate::descriptor::host::is_texture_view(&view)
                    {
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                }
                None => {
                    profile.add(PrepCounter::TableNullViews, 1);
                    host.make_null(index);
                    if used.is_some() {
                        once!(slot, "a table entry without a view");
                    }
                }
            }
        }
        true
    }
}
