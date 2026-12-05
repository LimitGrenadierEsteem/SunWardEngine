//! Opt-in sharded generation storage and immutable submission publications.
//! Writers retain the existing journal transaction ordering. Readers of a
//! covered submission use a versioned snapshot, never a partially noted batch.
#[cfg(test)]
use super::journal::Ahead;
use super::{PARTS, WHOLE};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock, atomic::AtomicU64},
};

#[cfg(test)]
use std::sync::atomic::Ordering::SeqCst;
mod radix;
use radix::Radix;
const SHARDS: usize = 64;
const BLOCK: usize = 256; // 16 MiB of guest address space per stripe.
#[derive(Clone)]
struct PageRecord {
    generation: u64,
    parts: Option<Arc<[u64; PARTS]>>,
    stamp: Option<Arc<OnceLock<u64>>>,
}
impl PageRecord {
    fn new() -> Self {
        Self {
            generation: 0,
            parts: None,
            stamp: None,
        }
    }
    fn resolve(&self, value: u64) -> u64 {
        if value == PREPARED {
            *self
                .stamp
                .as_ref()
                .expect("published stamp")
                .get()
                .expect("committed stamp")
        } else {
            value
        }
    }
    fn generation(&self) -> u64 {
        self.resolve(self.generation)
    }
    fn normalize(&mut self) {
        if let Some(stamp) = self.stamp.take() {
            let now = *stamp.get().expect("committed stamp");
            if self.generation == PREPARED {
                self.generation = now;
            }
            if let Some(parts) = &mut self.parts {
                for part in Arc::make_mut(parts) {
                    if *part == PREPARED {
                        *part = now;
                    }
                }
            }
        }
    }
}
enum ShardStorage {
    Flat(BTreeMap<usize, PageRecord>),
    Radix(Radix<PageRecord>),
}
impl Clone for ShardStorage {
    fn clone(&self) -> Self {
        match self {
            Self::Flat(map) => {
                cow_stat(0, map.len() as u64);
                Self::Flat(map.clone())
            }
            Self::Radix(tree) => Self::Radix(tree.clone()),
        }
    }
}
impl ShardStorage {
    fn new(radix: bool) -> Self {
        if radix {
            Self::Radix(Radix::new())
        } else {
            Self::Flat(BTreeMap::new())
        }
    }
    fn get(&self, page: usize) -> Option<&PageRecord> {
        match self {
            Self::Flat(m) => m.get(&page),
            Self::Radix(t) => t.get(page),
        }
    }
    fn entry_mut(&mut self, page: usize) -> &mut PageRecord {
        let init = PageRecord::new;
        match self {
            Self::Flat(m) => m.entry(page).or_insert_with(init),
            Self::Radix(t) => t.get_or_insert_with(page, init),
        }
    }
    fn get_mut_unique(&mut self, page: usize) -> Option<&mut PageRecord> {
        match self {
            Self::Flat(m) => m.get_mut(&page),
            Self::Radix(t) => t.get_mut_unique(page),
        }
    }
    fn visit(
        &self,
        first: usize,
        last: usize,
        mut f: impl FnMut(usize, &PageRecord) -> bool,
    ) -> bool {
        match self {
            Self::Flat(m) => m.range(first..last).all(|(&p, r)| f(p, r)),
            Self::Radix(t) => t.visit(first, last, f),
        }
    }
}
fn leaf_batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_JOURNAL_LEAF_BATCH").is_some_and(|v| v == "1"))
}
fn radix_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_JOURNAL_RADIX").is_some_and(|v| v == "1"))
}
#[cfg(feature = "diagnostics")]
static COW_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
fn cow_stat(kind: usize, count: u64) {
    #[cfg(feature = "diagnostics")]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        if *ON.get_or_init(|| {
            std::env::var_os("SCARLETT_JOURNAL_COW_PROFILE").is_some_and(|v| v == "1")
        }) {
            COW_COUNTS[kind].fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (kind, count);
}
#[derive(Clone)]
pub(super) struct ShardedPages {
    shards: [Arc<ShardStorage>; SHARDS],
}
impl ShardedPages {
    pub(super) fn new() -> Self {
        Self::new_mode(radix_enabled())
    }
    fn new_mode(radix: bool) -> Self {
        Self {
            shards: std::array::from_fn(|_| Arc::new(ShardStorage::new(radix))),
        }
    }
    fn shard(page: usize) -> usize {
        (page / BLOCK) % SHARDS
    }
    pub(super) fn note(&mut self, page: usize, mask: u16, now: u64, parts_on: bool) -> u64 {
        self.note_inner(page, mask, now, parts_on, None)
    }
    fn note_inner(
        &mut self,
        page: usize,
        mask: u16,
        now: u64,
        parts_on: bool,
        stamp: Option<&Arc<OnceLock<u64>>>,
    ) -> u64 {
        let map = Arc::make_mut(&mut self.shards[Self::shard(page)]);
        let record = map.entry_mut(page);
        Self::note_record(record, mask, now, parts_on, stamp)
    }
    fn note_record(
        record: &mut PageRecord,
        mask: u16,
        now: u64,
        parts_on: bool,
        stamp: Option<&Arc<OnceLock<u64>>>,
    ) -> u64 {
        let same = record
            .stamp
            .as_ref()
            .zip(stamp)
            .is_some_and(|(a, b)| Arc::ptr_eq(a, b));
        if !same {
            record.normalize();
            record.stamp = stamp.cloned();
        }
        let before = record.generation;
        record.generation = now;
        if mask == WHOLE || !parts_on {
            record.parts = None;
        } else {
            let parts = Arc::make_mut(
                record
                    .parts
                    .get_or_insert_with(|| Arc::new([before; PARTS])),
            );
            let mut remaining = mask;
            while remaining != 0 {
                let k = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                parts[k] = now;
            }
        }
        before
    }
    fn note_batch(
        &mut self,
        mut writes: &[(usize, u16)],
        now: u64,
        parts_on: bool,
        stamp: Option<&Arc<OnceLock<u64>>>,
        want_before: bool,
        before: &mut Vec<u64>,
        batch: bool,
    ) -> u64 {
        let mut touched = 0u64;
        while let Some(&(page, _)) = writes.first() {
            let shard = Self::shard(page);
            touched |= 1u64 << shard;
            let map = Arc::make_mut(&mut self.shards[shard]);
            while let Some(&(page, mask)) = writes.first() {
                if Self::shard(page) != shard {
                    break;
                }
                if batch
                    && Radix::<PageRecord>::has_group(writes)
                    && let ShardStorage::Radix(tree) = map
                {
                    let n = Radix::<PageRecord>::group_len(writes);
                    tree.update_group(&writes[..n], PageRecord::new, |record, &mask| {
                        let previous = Self::note_record(record, mask, now, parts_on, stamp);
                        if want_before {
                            before.push(previous);
                        }
                    });
                    writes = &writes[n..];
                } else {
                    let previous =
                        Self::note_record(map.entry_mut(page), mask, now, parts_on, stamp);
                    if want_before {
                        before.push(previous);
                    }
                    writes = &writes[1..];
                }
            }
        }
        touched
    }
    fn record_parts(record: Option<&PageRecord>, taken: u64) -> u16 {
        let Some(record) = record else {
            return WHOLE;
        };
        let Some(parts) = &record.parts else {
            return WHOLE;
        };
        // Resolve a committed shared stamp once, not once per subpage.
        let stamp = record
            .stamp
            .as_ref()
            .map(|s| *s.get().expect("committed stamp"));
        parts.iter().enumerate().fold(0, |mask, (k, &at)| {
            let generation = if at == PREPARED {
                stamp.expect("published stamp")
            } else {
                at
            };
            if generation > taken {
                mask | (1 << k)
            } else {
                mask
            }
        })
    }
    pub(super) fn parts_since(&self, page: usize, taken: u64) -> u16 {
        Self::record_parts(self.shards[Self::shard(page)].get(page), taken)
    }
    pub(super) fn parts_since_batch_into(&self, pages: &[(usize, u64)], out: &mut Vec<u16>) {
        self.parts_since_batch_mode(pages, out, leaf_batch_enabled());
    }
    fn parts_since_batch_mode(&self, mut pages: &[(usize, u64)], out: &mut Vec<u16>, batch: bool) {
        while let Some(&(page, taken)) = pages.first() {
            if batch && Radix::<PageRecord>::has_group(pages) {
                if let ShardStorage::Radix(tree) = &*self.shards[Self::shard(page)] {
                    let n = Radix::<PageRecord>::group_len(pages);
                    tree.read_group(&pages[..n], |record, &taken| {
                        out.push(Self::record_parts(record, taken))
                    });
                    pages = &pages[n..];
                    continue;
                }
            }
            out.push(self.parts_since(page, taken));
            pages = &pages[1..];
        }
    }
    pub(super) fn visit(
        &self,
        first: usize,
        last: usize,
        mut f: impl FnMut(usize, u64) -> bool,
    ) -> bool {
        if first >= last {
            return true;
        }
        // Normal resource ranges touch only a few stripes. For exceptional
        // sparse address spans, bound the number of lookups by the shard count.
        if (last - 1) / BLOCK - first / BLOCK > 4096 {
            let mut entries = Vec::new();
            for shard in &self.shards {
                shard.visit(first, last, |p, r| {
                    entries.push((p, r.generation()));
                    true
                });
            }
            entries.sort_unstable_by_key(|&(p, _)| p);
            return entries.into_iter().all(|(p, g)| f(p, g));
        }
        let mut at = first;
        while at < last {
            let end = last.min((at / BLOCK).saturating_add(1).saturating_mul(BLOCK));
            if !self.shards[Self::shard(at)].visit(at, end, |p, r| f(p, r.generation())) {
                return false;
            }
            at = end;
        }
        true
    }
}
#[derive(Clone, Copy)]
pub(super) enum History<'a> {
    Legacy(&'a BTreeMap<usize, u64>),
    Sharded(&'a ShardedPages),
}
impl History<'_> {
    pub(super) fn visit(
        self,
        first: usize,
        last: usize,
        mut f: impl FnMut(usize, u64) -> bool,
    ) -> bool {
        if first >= last {
            return true;
        }
        match self {
            Self::Legacy(map) => map.range(first..last).all(|(&p, &g)| f(p, g)),
            Self::Sharded(map) => map.visit(first, last, f),
        }
    }
    pub(super) fn entries(self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        self.visit(first, last, |p, g| {
            out.push((p, g));
            true
        });
        out
    }
}
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SHARDED_JOURNAL").is_some_and(|v| v == "1"))
}
mod publication;
#[cfg(test)]
use publication::Publication;
pub(super) use publication::{Snapshot, begin, finish, with_snapshot};
// Optimistic transactions: prepare COW maps outside the writer coordinator.
// Only touched shard identities are validated; unrelated commits do not conflict.
// A reserved generation is never visible to readers.
const PREPARED: u64 = u64::MAX;
pub(super) struct PreparedBatch {
    base: ShardedPages,
    staged: ShardedPages,
    touched: u64,
    before: Vec<u64>,
    stamp: Option<Arc<OnceLock<u64>>>,
}
impl PreparedBatch {
    pub(super) fn prepare(
        base: ShardedPages,
        writes: &[(usize, u16)],
        parts_on: bool,
        want_before: bool,
    ) -> Self {
        Self::prepare_mode(base, writes, parts_on, want_before, stamp_commit_enabled())
    }
    fn prepare_mode(
        base: ShardedPages,
        writes: &[(usize, u16)],
        parts_on: bool,
        want_before: bool,
        lazy: bool,
    ) -> Self {
        Self::prepare_leaf_mode(
            base,
            writes,
            parts_on,
            want_before,
            lazy,
            leaf_batch_enabled(),
        )
    }
    fn prepare_leaf_mode(
        base: ShardedPages,
        writes: &[(usize, u16)],
        parts_on: bool,
        want_before: bool,
        lazy: bool,
        batch: bool,
    ) -> Self {
        let stamp = lazy.then(|| Arc::new(OnceLock::new()));
        let mut staged = base.clone();
        let mut before = Vec::new();
        if want_before {
            before.reserve(writes.len());
        }
        let touched = staged.note_batch(
            writes,
            PREPARED,
            parts_on,
            stamp.as_ref(),
            want_before,
            &mut before,
            batch,
        );
        Self {
            base,
            staged,
            touched,
            before,
            stamp,
        }
    }
    pub(super) fn matches(&self, current: &ShardedPages) -> bool {
        let mut touched = self.touched;
        while touched != 0 {
            let i = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            if !Arc::ptr_eq(&self.base.shards[i], &current.shards[i]) {
                return false;
            }
        }
        true
    }
    pub(super) fn install(
        mut self,
        current: &mut ShardedPages,
        writes: &[(usize, u16)],
        now: u64,
    ) -> (Vec<u64>, Self) {
        debug_assert!(self.matches(current));
        assert_ne!(now, PREPARED);
        if let Some(stamp) = &self.stamp {
            assert!(stamp.set(now).is_ok(), "stamp committed twice");
        } else {
            for &(page, _) in writes {
                let map = Arc::get_mut(&mut self.staged.shards[ShardedPages::shard(page)])
                    .expect("private staged shard");
                let r = map
                    .get_mut_unique(page)
                    .expect("private prepared page path");
                if r.generation != PREPARED {
                    continue;
                }
                r.generation = now;
                if let Some(parts) = &mut r.parts {
                    let parts = Arc::get_mut(parts).expect("private staged subpages");
                    for part in parts {
                        if *part == PREPARED {
                            *part = now;
                        }
                    }
                }
            }
        }
        let mut touched = self.touched;
        while touched != 0 {
            let i = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            std::mem::swap(&mut current.shards[i], &mut self.staged.shards[i]);
        }
        (std::mem::take(&mut self.before), self)
    }
}
pub(super) fn resolve_previous(before: &mut [u64], now: u64) {
    for value in before {
        if *value == PREPARED {
            *value = now;
        }
    }
}
pub(super) fn stamp_commit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_JOURNAL_STAMP_COMMIT").is_some_and(|v| v == "1"))
}

pub(super) fn transactions_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var_os("SCARLETT_JOURNAL_TRANSACTIONS").is_some_and(|v| v == "1")
        })
}

static TRANSACTIONS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) fn transaction_stat(index: usize) {
    #[cfg(feature = "diagnostics")]
    TRANSACTIONS[index].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = index;
}
#[cfg(feature = "diagnostics")]
pub(super) fn transaction_detail() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [commits, conflicts, fallbacks] = TRANSACTIONS.each_ref().map(|n| n.swap(0, Relaxed));
    let [flat_records, radix_records, radix_branches] =
        COW_COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
    format!(
        "; shard_tx_commits={commits} shard_tx_conflicts={conflicts} shard_tx_fallbacks={fallbacks} journal_cow_flat_records={flat_records} journal_cow_radix_records={radix_records} journal_cow_radix_branches={radix_branches}"
    )
}
#[cfg(test)]
mod tests;
