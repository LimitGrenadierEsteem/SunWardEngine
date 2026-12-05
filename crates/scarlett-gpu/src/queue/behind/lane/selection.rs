//! Select independent queue heads without polling dependencies under the lane lock.
use super::*;

struct Head<A> {
    number: u64,
    queue: usize,
    ask: Option<A>,
    shows: bool,
}

impl<W: Work> Lane<W> {
    pub(super) fn select_ready(&self, limit: u64) -> Option<(u64, bool)> {
        self.select_ready_with(limit, super::super::super::forces)
    }

    /// The consumer is unique; producers can only append entries with
    /// numbers >= this scan's limit. Once observed, the front and existing
    /// independent heads cannot disappear while dependency checks run.
    pub(super) fn select_ready_with(
        &self,
        limit: u64,
        force: impl FnOnce() -> bool,
    ) -> Option<(u64, bool)> {
        let (number, queue, ask, mut folded) = {
            let state = self.lock();
            let e = state.items.front().filter(|e| e.number < limit)?;
            let Some(ask) = e.what.ask() else {
                return Some((e.number, false));
            };
            (e.number, e.queue, ask, e.what.folded())
        };
        // Most completed waits and translated lists are at the front. Do
        // not scan thousands of later entries or clone their asks first.
        if W::met(&ask) {
            return Some((number, false));
        }
        let force = force();
        let (first_other, others, may_force) = {
            let state = self.lock();
            let mut last_queue = queue;
            // The common Direct/Copy case needs no allocation for its
            // second independent queue head.
            let mut first_other: Option<Head<W::Ask>> = None;
            let mut others: Vec<Head<W::Ask>> = Vec::new();
            for e in state.items.iter().skip(1).take_while(|e| e.number < limit) {
                if e.queue == last_queue {
                    continue;
                }
                last_queue = e.queue;
                if e.queue == queue {
                    continue;
                }
                let known = if others.is_empty() {
                    first_other.as_ref().is_some_and(|h| h.queue == e.queue)
                } else {
                    others.iter().any(|h| h.queue == e.queue)
                };
                if known {
                    continue;
                }
                let ask = e.what.ask();
                let shows = e.what.shows();
                let unconditional = ask.is_none() && (!shows || !force);
                folded |= e.what.folded();
                let head = Head {
                    number: e.number,
                    queue: e.queue,
                    ask,
                    shows,
                };
                if first_other.is_none() && others.is_empty() {
                    first_other = Some(head);
                } else {
                    if let Some(first) = first_other.take() {
                        others.push(first);
                    }
                    others.push(head);
                }
                // Nothing later can win once this head is reached, even
                // if all earlier dependency-bearing heads are blocked.
                if unconditional {
                    break;
                }
            }
            (first_other, others, force && state.presents != 0)
        };
        if let Some(head) = first_other.iter().chain(&others).find(|h| match &h.ask {
            Some(ask) => W::met(ask),
            None => !h.shows || !force,
        }) {
            return Some((head.number, false));
        }
        // The counter rules out a present without a second full scan.
        // If a present exists it may be beyond this ticket's limit; check
        // the bounded prefix only on the rare forced path.
        if folded || !may_force {
            return None;
        }
        self.lock()
            .items
            .iter()
            .any(|e| e.number < limit && e.what.shows())
            .then_some((number, true))
    }
}
