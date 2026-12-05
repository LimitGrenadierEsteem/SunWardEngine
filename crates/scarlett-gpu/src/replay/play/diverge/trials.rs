//! trials.
use super::*;
impl Player {
    /// Runs the unit `runs` times (memory is as at its start, and is put
    /// back between runs) and compares. Memory is as the last run left it.
    pub(in crate::replay::play) fn trials(
        &mut self,
        reader: &Reader,
        unit: &Unit,
        states: &States,
        runs: u32,
        wait: bool,
    ) -> Result<Pieces> {
        let after = self.after(unit, states);
        let mut first: Option<Vec<Vec<u64>>> = None;
        let mut pieces = std::collections::BTreeSet::new();
        for run in 0..runs {
            if run > 0 {
                self.put_back_from(&after, states)?;
            }
            self.go(unit, wait)?;
            if runs == 1 {
                break;
            }
            let now = self.hashes_now(reader, &after)?;
            match &first {
                None => first = Some(now),
                Some(first) => {
                    for (p, (a, b)) in first.iter().zip(&now).enumerate() {
                        pieces.extend(
                            a.iter()
                                .zip(b)
                                .enumerate()
                                .filter(|(_, (a, b))| a != b)
                                .map(|(i, _)| (p, i)),
                        );
                    }
                }
            }
        }
        self.at = after;
        Ok(pieces.into_iter().collect())
    }

    /// Puts memory back to the start of a unit in `states`, from where the
    /// last run left it.
    pub(in crate::replay::play) fn put_back(&mut self, states: &States) -> Result<()> {
        let from = self.at.clone();
        self.put_back_from(&from, states)
    }

    pub(in crate::replay::play) fn put_back_from(
        &mut self,
        from: &States,
        to: &States,
    ) -> Result<()> {
        self.copy_masters(from, to, false)?;
        self.at = to.clone();
        Ok(())
    }

    /// What memory holds after the last run is the start of what follows.
    pub(in crate::replay::play) fn commit(
        &mut self,
        unit: &Unit,
        states: &mut States,
    ) -> Result<()> {
        *states = self.after(unit, states);
        self.copy_masters(&states.clone(), states, true)?;
        Ok(())
    }

    /// Copies the masters over the resources (which are in `from` and go to
    /// `to`), or the resources into the masters.
    pub(in crate::replay::play) fn copy_masters(
        &mut self,
        from: &States,
        to: &States,
        save: bool,
    ) -> Result<()> {
        let known: HashMap<u32, &ID3D12Resource> =
            self.masters.iter().map(|(id, m)| (*id, m)).collect();
        let (mut before, mut after, mut plain) = (Vec::new(), Vec::new(), Vec::new());
        let here = if save { COPY_SOURCE } else { COPY_DEST };
        for id in self.start.keys() {
            let Some(o) = self.objects.get(id) else {
                continue;
            };
            let (a, b) = (
                from.get(*id).unwrap_or(vec![COMMON]),
                to.get(*id).unwrap_or(vec![COMMON]),
            );
            let Some(m) = known.get(id) else {
                gpu::moves(&o.res, &a, &b, &mut plain);
                continue;
            };
            gpu::moves(&o.res, &a, &[here], &mut before);
            gpu::moves(&o.res, &[here], &b, &mut after);
            if save {
                before.push(gpu::transition(m, ALL, COPY_SOURCE, COPY_DEST));
                after.push(gpu::transition(m, ALL, COPY_DEST, COPY_SOURCE));
            }
        }
        let objects = &self.objects;
        self.worker.run(|list| {
            // SAFETY: an open list; live resources of one description.
            unsafe {
                barriers(list, &plain);
                barriers(list, &before);
                for (id, m) in &known {
                    if save {
                        list.CopyResource(*m, &objects[id].res);
                    } else {
                        list.CopyResource(&objects[id].res, *m);
                    }
                }
                barriers(list, &after);
            }
        })?;
        Ok(())
    }

    /// The masters hold another state than the frame's start now.
    pub(in crate::replay::play) fn restore_all(&mut self) -> Result<()> {
        self.note("the player's copies are no longer of the frame's start: load it again".into());
        Ok(())
    }
}
