//! Submission-numbered CPU-to-GPU transfer journal.
#[cfg(test)]
use super::copy_ranges::joined;
use super::copy_ranges::merge_joined;

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
pub(super) struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    pub(super) fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    pub(super) fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = merge_joined(std::mem::take(all), ranges),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    pub(super) fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    pub(super) fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    pub(super) fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn journal_union_preserves_submission_order_and_retirement() {
        let mut s = SentRuns::default();
        s.note_joined(3, vec![(0, 4), (8, 12)]);
        s.note_joined(5, vec![(20, 24)]);
        s.note_joined(3, vec![(4, 9), (16, 19)]);
        s.note_joined(4, vec![(3, 6)]);
        let mut out = Vec::new();
        s.near(2, 2, 21, &mut out);
        assert_eq!(out, [(0, 12), (16, 19), (20, 24), (3, 6)]);
        s.forget(3);
        out.clear();
        s.near(3, 0, 32, &mut out);
        assert_eq!(out, [(20, 24), (3, 6)]);
        s.forget(5);
        out.clear();
        s.near(0, 0, 32, &mut out);
        assert!(out.is_empty());
    }
}
