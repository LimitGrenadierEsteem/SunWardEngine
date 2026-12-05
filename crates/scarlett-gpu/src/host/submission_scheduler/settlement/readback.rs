//! Merge completed GPU writes before publishing guest completion.
use super::*;
impl Host {
    pub(super) fn merge_settlement(
        &self,
        submitted: &mut u64,
        items: &std::collections::VecDeque<Late>,
        flights: usize,
    ) {
        submitting(3, flights);
        let copying = std::time::Instant::now();
        let mut seen = std::collections::HashSet::new();
        let mut back = merge::BackMerge::new();
        for item in items {
            let Late::Run(flight) = item else {
                continue;
            };
            if let Some(card) = &flight.card {
                self.card_back(card, submitted, &mut seen);
            }
            for (shadow, ranges) in &flight.back {
                back.add(shadow, ranges);
            }
        }
        hand_back(&back.finish());
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}
