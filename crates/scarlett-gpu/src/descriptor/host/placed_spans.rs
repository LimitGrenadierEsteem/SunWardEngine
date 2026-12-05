//! placed spans.

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    pub(super) rule: Rule,
    pub(super) by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    pub(super) by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    pub(super) first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    pub(super) sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `SCARLETT_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `SCARLETT_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
pub(super) const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    pub(super) fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    pub(super) fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(at, _)| *at))
            .collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    pub(super) fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| {
            span.is_some_and(|s| s.0 == end)
        };
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start
            .entry(start)
            .or_insert_with(|| (end, Default::default()))
            .1
            .insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    pub(super) fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    pub(super) fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    pub(super) fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start
            .get(&start)?
            .1
            .iter()
            .filter_map(|slot| self.first.get(slot))
            .map(|&(first, _)| first)
            .min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    pub(super) fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start
            .range(start.saturating_add(HEAD)..end)
            .next()
            .map(|(at, _)| *at)
    }

    /// Iterate slots directly under the placed index lock.
    pub(super) fn slots_at_iter(&self, start: u64) -> impl Iterator<Item = u32> + '_ {
        self.by_start
            .get(&start)
            .into_iter()
            .flat_map(|span| span.1.iter().copied())
    }
    #[cfg(test)]
    pub(super) fn slots_at(&self, start: u64) -> Vec<u32> {
        self.slots_at_iter(start).collect()
    }

    /// Slot `index` holds no placed texture view any more.
    pub(super) fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// Remaps include a preceding overlapping texture even if another
    /// starts at the boundary. Writes exclude that predecessor in this case.
    pub(super) fn slots_overlapping(
        &self,
        start: u64,
        end: u64,
        write: bool,
    ) -> impl Iterator<Item = u32> + '_ {
        let valid = !write || end > start;
        let before = if !valid {
            None
        } else if write {
            self.by_start
                .range(..=start)
                .next_back()
                .filter(|(at, span)| **at < start && span.0 > start)
        } else {
            self.by_start
                .range(..start)
                .next_back()
                .filter(|(_, span)| span.0 > start)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..if valid { end } else { start }))
            .flat_map(|(_, span)| span.1.iter().copied())
            .filter(move |&slot| self.reaches(slot, start))
    }

    #[cfg(test)]
    pub(super) fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.slots_overlapping(start, end, false).collect()
    }
    #[cfg(test)]
    pub(super) fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        self.slots_overlapping(start, end, true).collect()
    }
}

#[cfg(test)]
mod iteration_tests {
    use super::*;
    #[test]
    fn iterator_matches_previous_overlap_and_write_boundaries() {
        let mut spans = Spans::default();
        for i in 0..512u32 {
            let start = 0x10000 + u64::from(i / 3) * 0x2000;
            spans.note(i, start, start + 0x9000, true);
            if i % 7 == 0 {
                spans.shows(i, 1, start + 0x1000);
            }
        }
        for start in [0, 0x10000, 0x11000, 0x12000, 0x13000, 0x80000, u64::MAX] {
            for width in [0, 1, 4096, 32768, 1048576] {
                let end = start.saturating_add(width);
                let old: Vec<_> = spans
                    .overlapping(start, end)
                    .iter()
                    .filter_map(|at| spans.by_start.get(at))
                    .flat_map(|s| s.1.iter().copied())
                    .filter(|&i| spans.reaches(i, start))
                    .collect();
                assert_eq!(spans.slots_in(start, end), old);
                let expected: Vec<_> = if end <= start {
                    Vec::new()
                } else {
                    let before = if spans.by_start.contains_key(&start) {
                        None
                    } else {
                        spans
                            .by_start
                            .range(..start)
                            .next_back()
                            .filter(|(_, s)| s.0 > start)
                            .map(|(_, s)| s)
                    };
                    before
                        .into_iter()
                        .chain(spans.by_start.range(start..end).map(|(_, s)| s))
                        .flat_map(|s| s.1.iter().copied())
                        .filter(|&i| spans.reaches(i, start))
                        .collect()
                };
                assert_eq!(spans.slots_holding(start, end), expected);
            }
        }
    }
}
