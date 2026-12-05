//! Conservative dependency and alias proofs for GPU-side steps.
use super::*;

/// A native recording may not use one fill destination for two executions
/// of the same recording under this relaxation. The caller passes graphics
/// command-list identities, without a COM interface cast.
pub(super) fn distinct_recordings(recordings: impl IntoIterator<Item = usize>) -> bool {
    crate::small_list::distinct_ids(recordings)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlacedWait {
    None,
    Source,
    Readers,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PlacedUse {
    pub(super) src: usize,
    pub(super) dst: usize,
    pub(super) len: usize,
    pub(super) shadow: usize,
    pub(super) wait: PlacedWait,
}

/// Returning Taken bypasses the outer CPU wait. After excluding only the
/// selected fills, every remaining CPU dependency must therefore be clear.
/// A placed copy may still snapshot its source into upload memory, and a
/// Host read is not marked asked by the ordinary plan. Keep both cases.
pub(super) fn front_cpu_reads_clear(
    does: &[Does],
    chosen: &[(usize, u32)],
    written: &[(usize, usize)],
    placed: &[PlacedUse],
) -> bool {
    if placed.iter().any(|p| p.wait == PlacedWait::Source) {
        return false;
    }
    let mut destinations: Vec<_> = placed
        .iter()
        .filter(|p| p.wait == PlacedWait::Readers)
        .map(|p| (p.dst, p.dst + p.len))
        .collect();
    join_ranges(&mut destinations, []);
    let mut taken = vec![false; does.len()];
    for &(i, _) in chosen {
        if i >= does.len() || !matches!(does[i], Does::Fill { .. }) {
            return false;
        }
        taken[i] = true;
    }
    let clear = |from, to| !touches(written, from, to) && !touches(&destinations, from, to);
    let mut native_placed = placed.iter();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            continue;
        }
        let okay = match *d {
            Does::Copy { dst, src, len, .. } => {
                clear(src, src + len) && !touches(written, dst, dst + len)
            }
            Does::Fill { src, len, .. } => clear(src, src + len),
            Does::Read { from, to, .. } => clear(from, to),
            // Conservatively treat every placed source as a possible CPU
            // read of another pending placed destination. GPU-only sources
            // may be refused too; no extra dependency is removed for them.
            Does::Placed { src, dst, len } => {
                let Some(p) = native_placed.next() else {
                    return false;
                };
                (p.src, p.dst, p.len) == (src, dst, len) && !touches(&destinations, src, src + len)
            }
            Does::Refresh { .. } => true,
            Does::Run => false,
        };
        if !okay {
            return false;
        }
    }
    native_placed.next().is_none()
}

/// A free placed copy updates title memory during preparation. Its declared
/// write protects only its own Shadow from a later refresh. Require that
/// exact Shadow for every overlapping source of a moved fill; equal guest
/// addresses alone do not establish coherent native copies.
pub(super) fn placed_fill_aliases(
    shadow: usize,
    from: usize,
    to: usize,
    placed: &[PlacedUse],
) -> bool {
    placed
        .iter()
        .all(|p| !meet((p.dst, p.dst + p.len), (from, to)) || p.shadow == shadow)
}

/// A refresh of another native copy would read title bytes before an
/// outstanding writer has landed them. Same-copy refreshes use the
/// existing pending-write machinery; unknown writer ownership stays a wait.
pub(super) fn front_refreshes_clear(
    refreshes: impl IntoIterator<Item = (usize, usize, usize)>,
    writers: &[(usize, usize, Option<usize>)],
    mut checks: usize,
) -> Option<bool> {
    let mut written: Vec<_> = writers.iter().map(|w| (w.0, w.1)).collect();
    join_ranges(&mut written, []);
    // Repeated refreshes of one copy share a conservative covering span.
    // Covering a hole can only refuse this opt-in, never omit a writer.
    let mut spans = std::collections::BTreeMap::<usize, (usize, usize)>::new();
    for (shadow, from, to) in refreshes {
        if from < to {
            let span = spans.entry(shadow).or_insert((from, to));
            *span = (span.0.min(from), span.1.max(to));
        }
    }
    for (shadow, span) in spans {
        // Test the merged span, not its constituents: Batch and the own
        // list's refreshes also cover the holes between their ranges.
        if !touches(&written, span.0, span.1) {
            continue;
        }
        for &(a, b, owner) in writers {
            checks = checks.checked_sub(1)?;
            if meet((a, b), span) && owner != Some(shadow) {
                return Some(false);
            }
        }
    }
    Some(true)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
pub(super) fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh {
            shadow: s,
            from: a,
            to: b,
        } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
pub(super) fn holder(
    writers: &[Writer],
    from: usize,
    to: usize,
) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => {
                return Err("flights write it through two host copies");
            }
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if shadow.in_place() || (from as u64) < start || to as u64 > start + len {
        return Err("no host copy holds all of it");
    }
    Ok(shadow)
}

/// What the steps of `runs` do, and which step each is (its list by address,
/// its place in it). `written`: what flights may write.
pub(super) fn does_of(
    written: &[(usize, usize)],
    runs: &[&HostList],
) -> (Vec<Does>, Vec<(usize, usize)>) {
    let mut does = Vec::new();
    // Which step each is. One list's lock at a time: a submission may
    // name a list twice.
    let mut steps = Vec::new();
    for list in runs {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: copy_blocked(written, dst, src, len).is_some(),
                },
                Step::Fill(_, src, len, to) => Does::Fill {
                    src: *src,
                    len: *len,
                    asked: read_blocked(written, *src, *len),
                    to: to.is_some(),
                },
                Step::Texture(staging, ..) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at + len,
                        asked: touches(written, at, at + len),
                    }
                }
                &Step::Plane((at, len), _) => Does::Read {
                    from: at,
                    to: at.saturating_add(len),
                    asked: touches(written, at, at.saturating_add(len)),
                },
                &Step::Host(_, (from, to)) if from < to => Does::Read {
                    from,
                    to,
                    asked: false,
                },
                Step::Refresh(shadow, at, len) => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: *at + *len,
                },
                Step::Run(_) => Does::Run,
                Step::Placed(p) => Does::Placed {
                    dst: p.dst,
                    src: p.src,
                    len: p.len,
                },
                Step::GpuWrite(..) | Step::Host(..) => continue,
            });
            steps.push((std::ptr::from_ref::<HostList>(list) as usize, i));
        }
    }
    (does, steps)
}
