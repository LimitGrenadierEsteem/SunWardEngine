//! Ordering due texture writes outside the descriptor queue lock.
use super::DueTextures;

impl DueTextures {
    pub(super) fn ordered(self, max: usize, partition: bool) -> Vec<(u32, u64)> {
        if max == 0 {
            return Vec::new();
        }
        let Self {
            mut again,
            mut fresh,
        } = self;
        if partition {
            trim_due(&mut again, &mut fresh, max);
        }
        again.sort_unstable_by(newest_first);
        again.truncate(max);
        if again.len() == max {
            return again;
        }
        fresh.sort_unstable_by(newest_first);
        Self { again, fresh }.ordered_sorted(max)
    }

    pub(super) fn count(&self) -> usize {
        self.again.len().saturating_add(self.fresh.len())
    }

    fn sort(&mut self) {
        self.again.sort_unstable_by(newest_first);
        self.fresh.sort_unstable_by(newest_first);
    }

    fn ordered_sorted(self, max: usize) -> Vec<(u32, u64)> {
        let Self { mut again, fresh } = self;
        again.truncate(max);
        let (mut new, mut old) = (0, fresh.len());
        while new < old && again.len() < max {
            again.push(fresh[new]);
            new += 1;
            if new < old && again.len() < max {
                old -= 1;
                again.push(fresh[old]);
            }
        }
        again
    }

    /// The second snapshot contains only newly due entries, not a second
    /// copy of the current horizon. Sort shared candidates at most once.
    pub(super) fn ordered_pair(
        mut self,
        mut additional: Self,
        max: usize,
        current_partition: bool,
        future_partition: bool,
    ) -> (Vec<(u32, u64)>, Vec<(u32, u64)>) {
        if max == 0 {
            return (Vec::new(), Vec::new());
        }
        if additional.count() == 0 {
            let current = self.ordered(max, current_partition);
            return (current.clone(), current);
        }
        if current_partition || future_partition {
            additional.again.extend_from_slice(&self.again);
            additional.fresh.extend_from_slice(&self.fresh);
            return (
                self.ordered(max, current_partition),
                additional.ordered(max, future_partition),
            );
        }
        self.sort();
        additional.sort();
        let future = Self {
            again: merge_sorted(&self.again, &additional.again),
            fresh: merge_sorted(&self.fresh, &additional.fresh),
        };
        (self.ordered_sorted(max), future.ordered_sorted(max))
    }
}

fn newest_first(a: &(u32, u64), b: &(u32, u64)) -> std::cmp::Ordering {
    b.1.cmp(&a.1)
}

// Write numbers are unique, including across both horizons.
fn merge_sorted(a: &[(u32, u64)], b: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].1 > b[j].1 {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

// Keep precisely the newest/oldest entries that the existing alternating
// selection consumes. Write numbers are unique, so partition preserves order.
pub(super) fn trim_due(again: &mut Vec<(u32, u64)>, fresh: &mut Vec<(u32, u64)>, max: usize) {
    let newest_first = |a: &(u32, u64), b: &(u32, u64)| b.1.cmp(&a.1);
    if max == 0 {
        again.clear();
        fresh.clear();
        return;
    }
    if again.len() > max {
        again.select_nth_unstable_by(max, newest_first);
        again.truncate(max);
    }
    let remaining = max.saturating_sub(again.len());
    if fresh.len() > remaining {
        if remaining == 0 {
            fresh.clear();
            return;
        }
        let newest = remaining.div_ceil(2);
        let oldest = remaining / 2;
        fresh.select_nth_unstable_by(newest, newest_first);
        if oldest > 0 {
            let tail = fresh.len() - oldest;
            fresh[newest..].select_nth_unstable_by(tail - newest, newest_first);
            fresh.copy_within(tail.., newest);
        }
        fresh.truncate(remaining);
    }
}
