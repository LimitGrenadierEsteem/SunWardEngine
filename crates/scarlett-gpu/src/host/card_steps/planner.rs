//! planner.
use super::*;

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Does {
    Copy {
        dst: usize,
        src: usize,
        len: usize,
        asked: bool,
    },
    /// `to`: its memory can be given the bytes on the card.
    Fill {
        src: usize,
        len: usize,
        asked: bool,
        to: bool,
    },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh {
        shadow: usize,
        from: usize,
        to: usize,
    },
    /// A copy that its list does on the card ([`place`]).
    Placed { dst: usize, src: usize, len: usize },
    /// Anything, anywhere.
    Run,
}

pub(super) fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
pub(super) fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

pub(super) fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
pub(super) fn plan(
    does: &[Does],
    stage: u32,
    by_order: bool,
    behind: &mut Option<(usize, usize)>,
) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => {
            Err("a buffer copy (SCARLETT_CARD_STEPS=2 does it on the card)")
        }
        Does::Fill { to: false, .. } => {
            Err("a fill of memory the card cannot be given the bytes of")
        }
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let mut taken_count = 0usize;
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    // Reuse temporary storage across dependency-closure rounds.
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    while !more.is_empty() {
        // Join once per round, rather than once per individual fill.
        for i in more.drain(..) {
            takes(&does[i])?;
            taken[i] = true;
            taken_count += 1;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                if r.0 < r.1 {
                    reads.push(r);
                }
                if w.0 < w.1 {
                    writes.push(w);
                }
            }
        }
        if !reads.is_empty() {
            join_ranges(&mut read, reads.drain(..));
        }
        if !writes.is_empty() {
            join_ranges(&mut written, writes.drain(..));
        }
        if taken_count > MOST {
            return Err("too many steps depend on it");
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes.
    for (p, d) in does.iter().enumerate() {
        if let Does::Placed { dst, src, len } = *d
            && (touched(&read, (dst, dst + len))
                || touched(&written, (dst, dst + len))
                || touched(&written, (src, src + len)))
        {
            let (to, from) = ((dst, dst + len), (src, src + len));
            let in_the_way = |i: usize| {
                reads_writes(&does[i]).is_some_and(|(r, w)| {
                    meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from))
                })
            };
            let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
            *behind = found.map(|i| (p, i));
            if !by_order || found.is_some() {
                return Err(BEHIND_PLACED);
            }
        }
    }
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                crate::intervals::insert(&mut behind, w);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err(
                    "a fill of memory the card cannot be given the bytes of reads what it writes",
                );
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(taken_count);
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for (i, _) in taken.iter().enumerate().filter(|(_, chosen)| **chosen) {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it.
        let mut inspect = |k: usize| {
            let (j, at): (usize, u32) = out[k];
            let Some((jr, jw)) = reads_writes(&does[j]) else {
                return;
            };
            if at >= level && (meet(jw, r) || meet(jw, w) || meet(jr, w)) {
                level = at + 1;
            }
        };
        if writes {
            (0..out.len()).for_each(&mut inspect);
        } else {
            copies.iter().copied().for_each(&mut inspect);
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
    }
    Ok(out)
}

/// First preserve the ordinary plan. Only its placed-copy refusal may
/// be reconsidered, and then only for fills that all precede every placed
/// destination they read. A selected Copy could feed the CPU upload source
/// of a placed copy: moving that write to the card would leave it stale.
/// The boolean says the narrower permission was actually needed.
#[cfg(any(test, not(feature = "diagnostics")))]
pub(super) fn submission_plan(
    does: &[Does],
    stage: u32,
    by_order: bool,
    front: bool,
) -> Result<(Vec<(usize, u32)>, bool), &'static str> {
    submission_plan_observed(does, stage, by_order, front, |_| {})
}

pub(super) fn submission_plan_observed(
    does: &[Does],
    stage: u32,
    by_order: bool,
    front: bool,
    conflict: impl FnOnce((usize, usize)),
) -> Result<(Vec<(usize, u32)>, bool), &'static str> {
    match plan(does, stage, by_order, &mut None) {
        Err(BEHIND_PLACED) if front && !by_order => {
            let mut behind = None;
            let chosen = plan(does, stage, true, &mut behind);
            // Observe only the actual ordered retry's refusal. The callback
            // cannot supply a plan or replace its original error.
            if chosen.as_ref().err().copied() == Some(BEHIND_PLACED)
                && let Some(pair) = behind
            {
                conflict(pair);
            }
            let chosen = chosen?;
            if chosen
                .iter()
                .any(|&(i, _)| !matches!(does[i], Does::Fill { .. }))
            {
                return Err("a title copy would move ahead of a placed copy's preparation");
            }
            Ok((chosen, true))
        }
        other => other.map(|chosen| (chosen, false)),
    }
}
