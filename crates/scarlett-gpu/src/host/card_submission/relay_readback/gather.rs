//! Select changed pieces, including all declarations of each flagged piece.
use super::*;
use crate::land;

pub(super) fn gather(
    plans: &[(&CardPlan, u64)],
    fetch: &mut Option<RelayFetch>,
    differs: Option<&[u32]>,
    gathering: std::time::Instant,
) -> (Vec<torn::Landed>, u64) {
    let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
    let mut total = 0u64;
    if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
        fetch.had.landing(first);
    }
    if let Some(differs) = differs {
        // Pieces caught while a later flight was at them (`torn`).
        let suspects = fetch.as_ref().map(|f| &f.suspects);
        let checking = upcheck::on();
        let skipping = land::skip_on();
        let mut seen = std::collections::HashSet::new();
        for &(plan, behind) in plans {
            plan.picked_found(differs);
            #[cfg(feature = "diagnostics")]
            plan.check_gpu_ro(differs);
            let fetched =
                wanted::Wanted::new(plan.ranges.iter().filter(|r| !r.picked).flat_map(|r| {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    let id = r.shadow.id();
                    (0..r.span.pieces).filter_map(move |p| {
                        let flagged = !r.compared
                            || differs
                                .get((r.at + p) as usize)
                                .is_none_or(|&d| torn::flagged(d));
                        let piece = r.span.first + p;
                        suspects
                            .map_or(flagged, |s| s.wanted((id, piece), flagged))
                            .then_some((copy, piece))
                    })
                }));
            for r in plan.ranges.iter().filter(|r| !r.picked) {
                let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                if checking {
                    upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                }
                for p in fetched.offsets(copy, r.span.first, r.span.pieces) {
                    let (lo, hi) = r.shadow.card_piece(&r.span, p);
                    if lo < hi && seen.insert((copy, lo, hi)) {
                        let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                        if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                            land::count(land::stat::HAD, 1);
                            land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                            if skipping {
                                // Had is fence-specific. A later plan may
                                // still need this exact range.
                                seen.remove(&(copy, lo, hi));
                                continue;
                            }
                        }
                        if checking {
                            upcheck::fetched(r.shadow.id(), lo);
                        }
                        pieces.push((r.shadow.clone(), lo, hi, total));
                        total += (hi - lo) as u64;
                    }
                }
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
    }
    if !pieces.is_empty() && land::on() {
        // In the order they are landed, each byte of a copy once.
        let keys: Vec<land::Piece> = pieces
            .iter()
            .map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo))
            .collect();
        total = 0;
        pieces = land::ordered(&keys)
            .into_iter()
            .map(|(i, title, len)| {
                let shadow = &pieces[i].0;
                let lo = title - shadow.span().0 as usize;
                let at = total;
                total += len as u64;
                (shadow.clone(), lo, lo + len, at)
            })
            .collect();
    }
    land::spent(land::stat::GATHER, gathering);
    (pieces, total)
}
