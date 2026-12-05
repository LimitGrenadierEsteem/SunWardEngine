//! Ownership validation, quarantine and completed-range reclamation.
use super::*;

impl<B: Clone> Pool<B> {
    pub(super) fn bind_gpu_va(&mut self, piece: Piece, base: u64) -> bool {
        if base == 0 || base.checked_add(piece.len).is_none() {
            return false;
        }
        if !self.ownership_matches(piece, ReturnState::Held) {
            return false;
        }
        let Some(owners) = &mut self.ownership else {
            return false;
        };
        let owner = owners.get_mut(&piece.allocation).expect("validated owner");
        if owner.gpu_va.is_some_and(|old| old != base) {
            return false;
        }
        owner.gpu_va = Some(base);
        true
    }

    pub(super) fn ownership_matches(&mut self, piece: Piece, state: ReturnState) -> bool {
        let Some(owners) = &self.ownership else {
            return true;
        };
        let owner = owners.get(&piece.allocation);
        if owner.is_some_and(|o| o.piece == piece && o.state == state) {
            return true;
        }
        self.ownership_rejected = self.ownership_rejected.saturating_add(1);
        let rejected = self.ownership_rejected;
        if rejected.is_power_of_two() {
            tracing::error!(
                ?piece,
                ?state,
                ?owner,
                rejected,
                "pool allocation ownership mismatch; range rejected"
            );
        }
        false
    }

    pub(super) fn queue_return(&mut self, piece: Piece, state: ReturnState) -> bool {
        if !self.ownership_matches(piece, ReturnState::Held) {
            return false;
        }
        if let Some(owners) = &mut self.ownership {
            owners
                .get_mut(&piece.allocation)
                .expect("validated owner")
                .state = state;
            self.ownership_queued += 1;
        }
        true
    }

    pub(super) fn give(&mut self, piece: Piece, now: u64) -> bool {
        self.give_after(piece, now, None)
    }

    pub(super) fn give_after(&mut self, piece: Piece, now: u64, frontier: Option<u64>) -> bool {
        if !self.queue_return(piece, ReturnState::Timed) {
            return false;
        }
        self.resting.push_back((now.saturating_add(REST), frontier, piece));
        true
    }

    // A piece is returned only by its final owner. For upload buffers the
    // owner's list retains it until reset after fence completion. Capture
    // the submission frontier conservatively; never infer completion by time.
    pub(super) fn give_fenced(&mut self, piece: Piece, submission: u64) -> bool {
        if !self.queue_return(piece, ReturnState::Fenced) {
            return false;
        }
        self.fenced.push(submission, piece);
        true
    }

    #[cfg(test)]
    pub(super) fn release_piece(&mut self, piece: Piece) -> bool {
        self.release_owned_piece(piece, ReturnState::Held)
    }

    pub(super) fn release_owned_piece(&mut self, piece: Piece, state: ReturnState) -> bool {
        if !self.ownership_matches(piece, state) {
            return false;
        }
        let Some(block) = self.blocks.get_mut(piece.block).and_then(Option::as_mut) else {
            tracing::error!(?piece, "pool return to missing block");
            return false;
        };
        if block.generation != piece.generation {
            tracing::error!(?piece, current = block.generation, "stale pool generation");
            return false;
        }
        if !block.free.can_give(piece.start, piece.len, block.capacity) {
            tracing::error!(
                ?piece,
                capacity = block.capacity,
                free = block.free.bytes(),
                "invalid or overlapping pool return; range rejected"
            );
            return false;
        }
        if let Some(owners) = &mut self.ownership {
            let owner = owners.remove(&piece.allocation).expect("validated owner");
            if owner.gpu_va.is_some() {
                attribution::retire(&mut self.retired, owner, now());
            }
            if state != ReturnState::Held {
                self.ownership_queued -= 1;
            }
        }
        if self.global_index.is_some() {
            self.give_indexed(piece)
        } else {
            block.free.give(piece.start, piece.len);
            block.free.whole(block.capacity)
        }
    }

    pub(super) fn reclaim_fenced(&mut self, completed: u64) -> bool {
        let _profile = crate::slow_profile::scope(
            "staging",
            "Pool::reclaim_fenced",
            self.fenced.bytes(),
            "pending_bytes",
        );
        let mut empty = false;
        // Only visit ranges whose submission has completed.
        while let Some(pieces) = self.fenced.pop_ready(completed) {
            for piece in pieces {
                empty |= self.release_owned_piece(piece, ReturnState::Fenced);
            }
        }
        empty
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    pub(super) fn rested(&mut self, now: u64) {
        self.reclaim(
            now,
            self.idle_override
                .unwrap_or_else(|| SPARES.load(Ordering::Relaxed)),
            false,
        );
    }

    pub(super) fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let _profile = crate::slow_profile::scope("staging", "Pool::reclaim", 0, "none");
        let any = self.reclaim_ranges(now);
        self.trim_spares(limit, sweep || any);
    }

    // Reclaim only ranges already eligible under their existing fence/time
    // policy. Release whole empty blocks, never partially occupied ones.
    pub(super) fn trim_empty(&mut self, tick: u64) -> u64 {
        let before = self.capacity();
        self.idle_override = Some(0);
        self.reclaim(tick, 0, true);
        before.saturating_sub(self.capacity())
    }

    // The soft cap may be exceeded by mandatory work. Trim only whole,
    // already reclaimed blocks; leave occupied/fenced/cooling pieces alone.
    pub(super) fn trim_above_capacity(&mut self, limit: u64) -> u64 {
        let before = self.capacity();
        let mut remaining = before;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if remaining <= limit {
                break;
            }
            if let Some(b) = block
                && b.free.whole(b.capacity)
            {
                remaining -= b.capacity;
                self.active_blocks -= 1;
                if let Some(index) = &mut self.global_index {
                    index.remove_empty(i, b);
                }
                *block = None;
            }
        }
        self.capacity_bytes = remaining;
        before - remaining
    }
}
