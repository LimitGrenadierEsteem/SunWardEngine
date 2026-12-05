//! Resolve source ownership and buffer offsets, before recording any GPU work.
use super::*;

pub(super) type Places = HashMap<(usize, usize, usize, u32), u64>;

pub(super) struct Resolved {
    pub(super) ops: Vec<Op>,
    pub(super) places: Places,
    pub(super) end: u64,
}

pub(super) fn front_placed(
    runs: &[&HostList],
    written: &[(usize, usize)],
    does: &[Does],
    chosen: &[(usize, u32)],
    front: bool,
) -> Result<Vec<PlacedUse>, &'static str> {
    let mut placed = Vec::new();
    if front {
        FRONT_FILLS[0].fetch_add(1, Ordering::Relaxed);
        if !distinct_recordings(runs.iter().map(|list| list.list.as_raw() as usize)) {
            return Err("a repeated native recording shares a front fill's destination");
        }
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::Placed(p) = step {
                    p.dst
                        .checked_add(p.len)
                        .ok_or("a placed copy's destination overflows")?;
                    p.src
                        .checked_add(p.len)
                        .ok_or("a placed copy's source overflows")?;
                    let wait = match p.waits(written) {
                        place::Waits::No => PlacedWait::None,
                        place::Waits::Yes => PlacedWait::Source,
                        place::Waits::ForReaders => PlacedWait::Readers,
                    };
                    // Bound the extra fill/placed identity comparisons.
                    if placed.len() == 32 {
                        return Err("too many placed copies for the front-fill proof");
                    }
                    placed.push(PlacedUse {
                        src: p.src,
                        dst: p.dst,
                        len: p.len,
                        shadow: Arc::as_ptr(&p.shadow) as usize,
                        wait,
                    });
                }
            }
        }
        if !front_cpu_reads_clear(does, chosen, written, &placed) {
            return Err("a remaining CPU read still needs a flight or placed-copy result");
        }
    }
    Ok(placed)
}

pub(super) fn resolve(
    runs: &[&HostList],
    does: &[Does],
    steps: &[(usize, usize)],
    chosen: &[(usize, u32)],
    placed: &[PlacedUse],
    front: bool,
) -> Result<Resolved, &'static str> {
    let mut writers = {
        let line = line();
        let mut all = writers(&line.line);
        all.extend(line.landing.iter().map(|w| Writer {
            shadow: w.shadow.clone(),
            ..*w
        }));
        all
    };
    let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
    // The places read (host copy, address, bytes, level): where in the
    // buffer between their bytes are.
    let mut places: HashMap<(usize, usize, usize, u32), u64> = HashMap::default();
    // Some 2,800 fills a frame, of a few hundred places: what holds each
    // is looked for once, as long as no copy is added to the writers.
    let mut held: HashMap<(usize, usize), Arc<Shadow>> = HashMap::default();
    let mut room = HashMap::default();
    let mut end = 0u64;
    for &(i, level) in chosen {
        let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
            continue;
        };
        let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
            continue;
        };
        if len == 0 {
            return Err("nothing to read");
        }
        let src_end = src.checked_add(len).ok_or("a read range overflows")?;
        let from = match held.entry((src, len)) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let from = holder(&writers, src, src_end)?;
                e.insert(from.clone());
                from
            }
        };
        let from_offset = from
            .native_span(src as u64, len as u64)
            .ok_or("native source buffer range does not fit")?
            .offset;
        if front && !placed_fill_aliases(Arc::as_ptr(&from) as usize, src, src_end, placed) {
            FRONT_FILLS[2].fetch_add(1, Ordering::Relaxed);
            return Err("a front fill and a placed destination use different host copies");
        }
        let place = (Arc::as_ptr(&from) as usize, src, len, level);
        let at = match places.entry(place) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let next = end
                    .checked_add(len as u64)
                    .filter(|&n| n <= BETWEEN)
                    .ok_or("too much at once")?;
                if !mapped(src, src_end, &mut room) {
                    return Err("not all of what it reads is mapped");
                }
                let at = end;
                end = next.next_multiple_of(256);
                e.insert(at);
                at
            }
        };
        let (to, to_offset) = match does[i] {
            Does::Copy { .. } => {
                let dst_end = dst.checked_add(len).ok_or("a write range overflows")?;
                let to = holder(&writers, dst, dst_end)?;
                let offset = to
                    .native_span(dst as u64, len as u64)
                    .ok_or("native destination buffer range does not fit")?
                    .offset;
                if elsewhere(does, Arc::as_ptr(&to) as usize, dst, dst_end) {
                    return Err("another host copy of what it writes is read");
                }
                if !mapped(dst, dst_end, &mut room) {
                    return Err("not all of what it writes is mapped");
                }
                // What the steps behind it read of it is in that host
                // copy, or nowhere.
                writers.push(Writer {
                    shadow: Some(to.clone()),
                    from: dst,
                    to: dst_end,
                    copy: true,
                });
                held.clear();
                (To::Copy(to, dst), offset)
            }
            _ => match fill_to(runs, steps[i]) {
                Some(FillTo::Slot(heap, index)) => (To::Slot(heap, index), 0),
                Some(FillTo::Buffer(buffer)) => {
                    if !crate::host::native_copy_span::fits(&buffer, 0, len as u64) {
                        return Err("native fill destination buffer range does not fit");
                    }
                    (To::Buffer(buffer), 0)
                }
                None if front => return Err("a front fill's destination changed"),
                None => continue,
            },
        };
        ops.push(Op {
            from: (from, src),
            from_offset,
            to_offset,
            len,
            at,
            level,
            to,
        });
    }
    if front {
        let owned: Vec<_> = writers
            .iter()
            .map(|w| {
                (
                    w.from,
                    w.to,
                    w.shadow.as_ref().map(|s| Arc::as_ptr(s) as usize),
                )
            })
            .collect();
        let original = does.iter().filter_map(|d| match *d {
            Does::Refresh { shadow, from, to } => Some((shadow, from, to)),
            _ => None,
        });
        let generated = ops.iter().flat_map(|op| {
            let read = (
                Arc::as_ptr(&op.from.0) as usize,
                op.from.1,
                op.from.1 + op.len,
            );
            let write = match &op.to {
                To::Copy(to, dst) => Some((Arc::as_ptr(to) as usize, *dst, *dst + op.len)),
                _ => None,
            };
            std::iter::once(read).chain(write)
        });
        match front_refreshes_clear(original.chain(generated), &owned, 65536) {
            Some(true) => {}
            Some(false) => {
                FRONT_FILLS[2].fetch_add(1, Ordering::Relaxed);
                return Err("a remaining refresh uses another copy of a flight's writes");
            }
            None => return Err("the front-fill refresh proof exceeds its check budget"),
        }
    }
    Ok(Resolved { ops, places, end })
}
