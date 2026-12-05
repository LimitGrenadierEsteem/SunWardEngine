//! inspection.
use super::*;
impl Player {
    /// A command in words: its pipeline, what its list bound for it, and the
    /// barriers since the last command that worked.
    pub(in crate::replay::play) fn describe(&self, cmds: &[Cmd], at: usize) -> String {
        let mut pso = NONE;
        let mut binds: BTreeMap<(bool, u32), String> = BTreeMap::new();
        let mut since: Vec<String> = Vec::new();
        let mut targets = String::new();
        for c in &cmds[..at] {
            match c {
                Cmd::Pipeline { pso: p } => pso = *p,
                Cmd::RootSignature { graphics, .. } => binds.retain(|k, _| k.0 != *graphics),
                Cmd::RootView {
                    graphics,
                    kind,
                    param,
                    va,
                } => {
                    let kind = ["", "cbv", "srv", "uav"]
                        .get(*kind as usize)
                        .copied()
                        .unwrap_or("");
                    let text = match va {
                        Va::At { res, offset } => {
                            format!("{kind} {} +{offset:#x}", self.called(*res))
                        }
                        _ => format!("{kind} null"),
                    };
                    binds.insert((*graphics, *param), text);
                }
                Cmd::Table {
                    graphics,
                    param,
                    heap,
                    slot,
                } => {
                    binds.insert(
                        (*graphics, *param),
                        format!("table heap {heap} slot {slot}"),
                    );
                }
                Cmd::Constants {
                    graphics,
                    param,
                    offset,
                    values,
                } => {
                    let text = format!("constants +{offset} {values:x?}");
                    binds
                        .entry((*graphics, *param))
                        .and_modify(|t| *t = format!("{t}, {text}"))
                        .or_insert(text);
                }
                Cmd::Targets { colors, depth } => {
                    let all: Vec<String> = colors
                        .iter()
                        .chain(depth)
                        .map(|s| self.called(s.res))
                        .collect();
                    targets = all.join(", ");
                }
                Cmd::Barriers { all } => since.extend(all.iter().map(|b| match b {
                    Barrier::Transition {
                        res, before, after, ..
                    } => format!("{} {before:#x}->{after:#x}", self.called(*res)),
                    Barrier::Uav { res: 0, .. } => "all uav".into(),
                    Barrier::Uav { res, .. } => format!("uav {}", self.called(*res)),
                    Barrier::Alias { .. } => "alias".into(),
                })),
                _ => {}
            }
            if c.works() {
                since.clear();
            }
        }
        let graphics = !matches!(cmds[at], Cmd::Dispatch { .. });
        let binds: Vec<String> = binds
            .iter()
            .filter(|(k, _)| k.0 == graphics)
            .map(|(k, t)| format!("[{}] {t}", k.1))
            .collect();
        let mut text = format!("{:?}", cmds[at]);
        if cmds[at].runs_shaders() {
            text += &format!(" of {}", self.pipeline_name(pso));
            text += &format!("\n    bound: {}", binds.join("; "));
            if graphics && !targets.is_empty() {
                text += &format!("\n    targets: {targets}");
            }
        }
        text + &format!(
            "\n    barriers since the command before: {}",
            since.join("; ")
        )
    }

    /// Says which lists (of the list in `s.lists`: which commands) change
    /// words of a buffer, and to what.
    pub fn watch(
        &mut self,
        s: &Search,
        parts: &[(u32, u64, u64)],
        say: &mut dyn FnMut(String),
    ) -> Result<()> {
        let mut report = Report::default();
        let submits = self.edited(&s.options, &mut report, &[]);
        self.restore(true)?;
        self.fresh = false;
        let words = |p: &mut Player| -> Result<Vec<Vec<u32>>> {
            parts
                .iter()
                .map(|&(id, at, len)| {
                    let bytes = p.slice(id, at, len)?;
                    Ok(bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap_or_default()))
                        .collect())
                })
                .collect()
        };
        let mut was = words(self)?;
        say(format!("at the start: {was:x?}"));
        let mut global = 0u32;
        for (i, lists) in submits.iter().enumerate() {
            for (j, cmds) in lists.iter().enumerate() {
                let here = global;
                global += 1;
                let inside = s.lists.is_some_and(|(a, b)| (a..=b).contains(&here));
                let mut cuts: Vec<usize> = vec![0];
                if inside {
                    cuts.extend((0..cmds.len()).filter(|&c| cmds[c].works()).map(|c| c + 1));
                }
                if *cuts.last().unwrap_or(&0) != cmds.len() {
                    cuts.push(cmds.len());
                }
                for k in 0..cuts.len() - 1 {
                    let unit = Unit {
                        submit: i,
                        cmds,
                        from: cuts[k],
                        to: cuts[k + 1],
                        delta: j == 0 && k == 0,
                    };
                    self.go(&unit, s.wait_all)?;
                    let now = words(self)?;
                    if now != was {
                        if inside {
                            let last = (unit.from..unit.to)
                                .rev()
                                .find(|&c| cmds[c].works())
                                .unwrap_or(unit.to - 1);
                            say(format!(
                                "list {here} (submission {i}, its list {j}) command {last}: {}",
                                self.describe(cmds, last)
                            ));
                        } else {
                            say(format!("list {here} (submission {i}, its list {j})"));
                        }
                        for (n, (a, b)) in was.iter().zip(&now).enumerate() {
                            let changed: Vec<String> = a
                                .iter()
                                .zip(b)
                                .enumerate()
                                .filter(|(_, (a, b))| a != b)
                                .take(40)
                                .map(|(w, (a, b))| format!("+{:#x}: {a:x} -> {b:x}", w * 4))
                                .collect();
                            if !changed.is_empty() {
                                say(format!("    part {n}: {}", changed.join(", ")));
                            }
                        }
                        was = now;
                    }
                }
                if s.options.only.is_some_and(|(_, b)| here >= b) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Each draw of one list whose pipeline's name has `text` in it, run
    /// alone (with what prepares its arguments) from the memory at the list's
    /// start, `runs` times: how many different contents its targets get.
    pub fn diverge_draws(
        &mut self,
        s: &Search,
        text: &str,
        say: &mut dyn FnMut(String),
    ) -> Result<()> {
        let mut report = Report::default();
        let submits = self.edited(&s.options, &mut report, &[]);
        let flat: Vec<(usize, usize, &Vec<Cmd>)> = submits
            .iter()
            .enumerate()
            .flat_map(|(i, lists)| lists.iter().enumerate().map(move |(j, c)| (i, j, c)))
            .collect();
        let wanted = s.lists.map_or(0, |l| l.0 as usize);
        self.restore(true)?;
        self.fresh = false;
        let mut states = self.start_states();
        for (here, &(i, j, cmds)) in flat.iter().enumerate() {
            if here < wanted {
                let unit = Unit {
                    submit: i,
                    cmds,
                    from: 0,
                    to: cmds.len(),
                    delta: j == 0,
                };
                self.go(&unit, s.wait_all)?;
                self.commit(&unit, &mut states)?;
                if flat.get(here + 1).is_none_or(|n| n.0 != i) {
                    states.decay();
                }
                self.at = states.clone();
                continue;
            }
            let mut last = 0;
            let mut pso = NONE;
            let mut targets: Vec<u32> = Vec::new();
            for (c, cmd) in cmds.iter().enumerate() {
                match cmd {
                    Cmd::Pipeline { pso: p } => pso = *p,
                    Cmd::Targets { colors, depth } => {
                        targets = colors
                            .iter()
                            .chain(depth)
                            .map(|s| s.res)
                            .filter(|r| *r != NONE)
                            .collect()
                    }
                    _ => {}
                }
                if !matches!(
                    cmd,
                    Cmd::Indirect { .. }
                        | Cmd::Draw { .. }
                        | Cmd::DrawIndexed { .. }
                        | Cmd::DispatchMesh { .. }
                ) {
                    continue;
                }
                let from = std::mem::replace(&mut last, c + 1);
                if !self.pipeline_name(pso).contains(text) {
                    continue;
                }
                targets.sort_unstable();
                targets.dedup();
                let reader = self.reader(&targets)?;
                let unit = Unit {
                    submit: i,
                    cmds,
                    from,
                    to: c + 1,
                    delta: false,
                };
                // Barriers before it in the list are made up for: textures
                // are in the states the list has them in here.
                let mut before = states.clone();
                let mut all = Vec::new();
                cmds[..from]
                    .iter()
                    .for_each(|c| states::changes(c, &mut all));
                all.iter().for_each(|c| before.change(c));
                let after = self.after(&unit, &before);
                let mut kinds: HashMap<Vec<Vec<u64>>, u32> = HashMap::new();
                for _ in 0..s.runs {
                    let at = self.at.clone();
                    self.copy_masters(&at, &before, false)?;
                    self.at = before.clone();
                    self.go(&unit, s.wait_all)?;
                    self.at = after.clone();
                    *kinds.entry(self.hashes_now(&reader, &after)?).or_default() += 1;
                }
                let at = self.at.clone();
                self.copy_masters(&at, &before, false)?;
                self.at = before.clone();
                if kinds.len() > 1 || std::env::var_os("SCARLETT_REPLAY_PEEK").is_some() {
                    self.peek(cmds, c, i, say)?;
                }
                let mut counts: Vec<u32> = kinds.values().copied().collect();
                counts.sort_unstable();
                say(format!(
                    "command {c} (from {from}) {:?} of {}: {} outcomes {counts:?}",
                    cmd,
                    self.pipeline_name(pso),
                    counts.len()
                ));
            }
            break;
        }
        Ok(())
    }
}
