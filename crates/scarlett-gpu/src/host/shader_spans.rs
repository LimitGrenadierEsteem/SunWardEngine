//! shader spans.
use super::*;

/// Adds the written range `span` with `mark` to `spans`: one already there
/// takes the newer mark (the title declares the same views draw after draw).
pub(super) fn note_span(spans: &mut Vec<(usize, usize, u64)>, span: (usize, usize), mark: u64) {
    match spans.iter_mut().rev().find(|s| (s.0, s.1) == span) {
        Some(s) => s.2 = mark,
        None => spans.push((span.0, span.1, mark)),
    }
}

/// Whether a range of `spans` written after `mark` meets `[from, to)`.
pub(super) fn written_since(
    spans: &[(usize, usize, u64)],
    (from, to): (usize, usize),
    mark: u64,
) -> bool {
    spans
        .iter()
        .any(|&(a, b, m)| m > mark && a < to && from < b)
}

/// Title memory ranges declared written, each with the mark of its latest
/// declaration: by the 1 MiB pieces they meet, and those wider than
/// [`ShaderSpans::WIDE`] pieces in one list. By title address, not by host
/// copy: the view a culling pass writes through may be another copy of the
/// bytes than the one the arguments are read from.
#[derive(Default)]
pub(super) struct ShaderSpans {
    pub(super) pieces: std::collections::HashMap<
        usize,
        Vec<(usize, usize, u64)>,
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    pub(super) wide: Vec<(usize, usize, u64)>,
}

#[cfg(test)]
mod indirect_status_tests {
    use super::*;

    #[test]
    fn history_and_snapshot_invalidation_agree_with_original_queries() {
        let mut spans = ShaderSpans::default();
        let p = ShaderSpans::PIECE;
        spans.note((100, 200), 1);
        spans.note((p - 8, p + 8), 3);
        spans.note((p * 20, p * 40), 5);
        for span in [
            (99, 100),
            (100, 101),
            (199, 201),
            (p - 4, p + 4),
            (p * 19, p * 21),
            (p * 40, p * 41),
            (0, 0),
        ] {
            for mark in 0..=6 {
                assert_eq!(
                    spans.indirect_status(span, mark, 5),
                    (spans.since(span, mark), spans.since(span, 0))
                );
            }
        }
        let empty = ShaderSpans::default();
        assert_eq!(empty.indirect_status((100, 200), 0, 0), (false, false));
    }
}

impl ShaderSpans {
    pub(super) const PIECE: usize = 1 << 20;
    pub(super) const WIDE: usize = 16;

    pub(super) fn note(&mut self, (from, to): (usize, usize), mark: u64) {
        if to <= from {
            return;
        }
        let (first, last) = (from / Self::PIECE, (to - 1) / Self::PIECE);
        if last - first >= Self::WIDE {
            note_span(&mut self.wide, (from, to), mark);
            return;
        }
        for piece in first..=last {
            note_span(self.pieces.entry(piece).or_default(), (from, to), mark);
        }
    }

    /// The two answers must come from the same recording snapshot.
    pub(super) fn indirect_status(
        &self,
        span: (usize, usize),
        oldest: u64,
        latest: u64,
    ) -> (bool, bool) {
        let after = latest > oldest && self.since(span, oldest);
        let written = after || (oldest != 0 && latest != 0 && self.since(span, 0));
        (after, written)
    }

    pub(super) fn since(&self, (from, to): (usize, usize), mark: u64) -> bool {
        if to <= from {
            return false;
        }
        written_since(&self.wide, (from, to), mark)
            || (from / Self::PIECE..=(to - 1) / Self::PIECE).any(|piece| {
                self.pieces
                    .get(&piece)
                    .is_some_and(|spans| written_since(spans, (from, to), mark))
            })
    }
}
