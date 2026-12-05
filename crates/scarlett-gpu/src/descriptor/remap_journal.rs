//! Bounded remap history. Overload broadens coverage instead of losing it.
pub(super) fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next,last| {
        if next.0 > last.1 { return false; }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Returns true if overflow required conservative broadening.
pub(super) fn record(ranges: &mut Vec<(u64,u64)>, start:u64, end:u64, limit:usize) -> bool {
    if start >= end { return false; }
    if let Some(last)=ranges.last_mut()
        && start <= last.1 && end >= last.0
    {
        last.0=last.0.min(start);
        last.1=last.1.max(end);
        return false;
    }
    ranges.push((start,end));
    if ranges.len() <= limit.max(1) { return false; }
    join(ranges);
    if ranges.len() <= limit.max(1) { return false; }
    // Preserve every pending invalidation, even when the consumer stalls.
    let first=ranges[0].0;
    let last=ranges.last().unwrap().1;
    ranges.clear();
    ranges.push((first,last));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlaps_and_reverse_adjacency_are_coalesced() {
        let mut r=vec![(20,30)];
        assert!(!record(&mut r,10,20,4));
        assert!(!record(&mut r,15,40,4));
        assert_eq!(r,vec![(10,40)]);
    }
    #[test]
    fn overflow_never_discards_pending_invalidation() {
        let mut r=Vec::new();
        for (a,b) in [(2,3),(8,9),(16,17)] { record(&mut r,a,b,2); }
        assert_eq!(r,vec![(2,17)]);
        record(&mut r,30,31,2);
        assert!(record(&mut r,40,41,2));
        assert_eq!(r,vec![(2,41)]);
    }
    #[test]
    fn compaction_precedes_broadening() {
        let mut r=vec![(20,30),(10,15)];
        assert!(!record(&mut r,15,20,2));
        join(&mut r);
        assert_eq!(r,vec![(10,30)]);
    }
}
