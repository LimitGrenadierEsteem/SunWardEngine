//! state_tracking.
use super::*;
impl Player {
    /// The states of textures at the frame's start.
    pub(in crate::replay::play) fn start_states(&self) -> States {
        let mut states = States::default();
        for (id, all) in &self.start {
            let Some(o) = self.objects.get(id) else {
                continue;
            };
            let flags = self.frame.resources[o.index].desc.flags;
            let decays = flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0 != 0;
            states.add(*id, o.subs, all[0], decays);
            for (i, s) in all.iter().enumerate().filter(|_| all.len() > 1) {
                states.change(&states::Change {
                    res: *id,
                    sub: i as u32,
                    after: *s,
                    promoted: false,
                    alias: false,
                });
            }
        }
        states
    }

    pub(in crate::replay::play) fn after(&self, unit: &Unit, states: &States) -> States {
        let mut after = states.clone();
        let mut all = Vec::new();
        for c in &unit.cmds[unit.from..unit.to] {
            states::changes(c, &mut all);
        }
        all.iter().for_each(|c| after.change(c));
        after
    }

    /// Says which resources that are not put back before a run are changed
    /// by one all the same.
    pub fn check_written(&mut self, say: &mut dyn FnMut(String)) -> Result<()> {
        // What is put back, is as it was.
        {
            let ids: Vec<u32> = self.masters.iter().map(|m| m.0).collect();
            let reader = self.reader(&ids)?;
            let start = self.start_states();
            let before = self.hashes_now(&reader, &start)?;
            let mut again = self.hashes_now(&reader, &start)?;
            say(format!(
                "read twice, {} parts differ",
                before.iter().zip(&again).filter(|(a, b)| a != b).count()
            ));
            for i in 0..3 {
                self.run(&Options {
                    loops: 1,
                    ..Options::default()
                })?;
                let ran = {
                    let end: Vec<(u32, Vec<u32>)> =
                        self.end.iter().map(|(k, v)| (*k, v.clone())).collect();
                    let mut s = start.clone();
                    for (id, v) in end {
                        for (sub, st) in v.iter().enumerate() {
                            let sub = if v.len() == 1 { ALL } else { sub as u32 };
                            s.change(&states::Change {
                                res: id,
                                sub,
                                after: *st,
                                promoted: false,
                                alias: false,
                            });
                        }
                    }
                    self.hashes_now(&reader, &s)?
                };
                self.restore(true)?;
                again = self.hashes_now(&reader, &start)?;
                let differ: Vec<usize> = (0..before.len())
                    .filter(|&i| before[i] != again[i])
                    .collect();
                let changed = (0..before.len()).filter(|&i| before[i] != ran[i]).count();
                say(format!(
                    "run {i}: {changed} parts changed by the frame, {} not put back as they were",
                    differ.len()
                ));
                for &d in differ.iter().take(20) {
                    let pieces = before[d]
                        .iter()
                        .zip(&again[d])
                        .filter(|(a, b)| a != b)
                        .count();
                    say(format!(
                        "    {} {:?}: {pieces} of {} pieces",
                        self.called(reader.parts[d].id),
                        reader.parts[d].sub.map(|s| s.0),
                        before[d].len()
                    ));
                }
            }
        }
        let put_back: HashSet<u32> = self.masters.iter().map(|m| m.0).collect();
        let others: Vec<u32> = self
            .objects
            .keys()
            .copied()
            .filter(|id| !put_back.contains(id))
            .collect();
        let reader = self.reader(&others)?;
        self.restore(true)?;
        let start = self.start_states();
        let before = self.hashes_now(&reader, &start)?;
        let o = Options {
            loops: 1,
            ..Options::default()
        };
        self.run(&o)?;
        self.restore(true)?;
        let after = self.hashes_now(&reader, &start)?;
        let mut n = 0;
        for (i, (a, b)) in before.iter().zip(&after).enumerate() {
            let pieces = a.iter().zip(b).filter(|(a, b)| a != b).count();
            if pieces > 0 {
                n += 1;
                let p = &reader.parts[i];
                let r = &self.frame.resources[self.objects[&p.id].index];
                say(format!(
                    "not put back, but changed: {} {:?} idle {} late {}: {pieces} pieces of {}",
                    self.called(p.id),
                    r.place,
                    r.idle,
                    r.late,
                    a.len()
                ));
            }
        }
        say(format!(
            "{} parts of {} resources looked at, {n} changed",
            reader.parts.len(),
            others.len()
        ));
        Ok(())
    }
}
