//! Record selected work in the proven dependency-level order.
use super::selection::Places;
use super::*;
type Region<'a> = (&'a ID3D12Resource, u64, u64, u64);

pub(super) fn record_ops(
    own: &Own,
    ops: &[Op],
    places: &mut Places,
    end: u64,
    direct: Option<Vec<crate::host::native_copy_span::DirectCopy<'_>>>,
) -> Vec<(Arc<Shadow>, usize, usize)> {
    // First every refresh, then the writes: the bytes compared with are
    // the title's. (One step for each host copy, over all that is read of
    // it: a flush brings a copy up to date from the first range asked for
    // to the last, whatever the steps.)
    let mut spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
    for op in ops {
        let to = match &op.to {
            To::Copy(to, dst) => Some((to, *dst)),
            _ => None,
        };
        for (shadow, at) in std::iter::once((&op.from.0, op.from.1)).chain(to) {
            let span = spans
                .entry(Arc::as_ptr(shadow) as usize)
                .or_insert_with(|| (shadow.clone(), at, at + op.len));
            (span.1, span.2) = (span.1.min(at), span.2.max(at + op.len));
        }
    }
    for (shadow, from, to) in spans.into_values() {
        shadow.refresh(&own.list, from as u64, (to - from) as u64);
    }
    let mut copied = Vec::new();
    for op in ops {
        if let To::Copy(to, dst) = &op.to {
            to.gpu_writes(&own.list, *dst as u64, op.len as u64);
            copied.push((to.clone(), *dst, *dst + op.len));
        } else if let To::Buffer(buffer) = &op.to {
            // The prelude owns its native destination until submission
            // retirement, even if the original guest recording is reset.
            own.list.keep(buffer);
        }
    }
    #[cfg(feature = "diagnostics")]
    own.list.note_op(|| {
        format!(
            "{} copies of title memory done on the card, {end} bytes (SCARLETT_CARD_STEPS)",
            ops.len()
        )
    });
    let _ = end;
    if let Some(direct) = direct {
        for copy in direct {
            copy.record(&own.list.list);
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| {
            format!(
                "{} direct native copies, avoided {} intermediate bytes",
                ops.len(),
                ops.iter().map(|op| op.len as u64).sum::<u64>()
            )
        });
        own.list.close();
        return copied;
    }
    let max = ops.iter().map(|op| op.level).max().unwrap_or(0);
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    if max == 0 {
        record_level(0, own, ops.iter(), places, &mut reads, &mut writes);
    } else if max <= 15 {
        for level in 0..=max {
            record_level(
                level,
                own,
                ops.iter().filter(|op| op.level == level),
                places,
                &mut reads,
                &mut writes,
            );
        }
    } else {
        let groups = groups::Grouped::new(
            max as usize + 1,
            ops.iter().enumerate().map(|(i, op)| (i, op.level as usize)),
        );
        for level in 0..=max {
            record_level(
                level,
                own,
                groups.at(level as usize).iter().map(|&i| &ops[i]),
                places,
                &mut reads,
                &mut writes,
            );
        }
    }
    own.list.close();
    copied
}

fn record_level<'a>(
    level: u32,
    own: &Own,
    ops: impl Iterator<Item = &'a Op>,
    places: &mut Places,
    reads: &mut Vec<Region<'a>>,
    writes: &mut Vec<Region<'a>>,
) {
    reads.clear();
    writes.clear();
    for op in ops {
        let len = op.len as u64;
        let read = (&op.from.0.buffer, op.from_offset, op.at, len);
        // (Each place once.)
        if places
            .remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level))
            .is_some()
        {
            reads.push(read);
        }
        match &op.to {
            To::Copy(to, _) => writes.push((&to.buffer, op.to_offset, op.at, len)),
            To::Buffer(buffer) => writes.push((buffer, op.to_offset, op.at, len)),
            To::Slot(..) => {}
        }
    }
    record(
        level == 0,
        &own.list.list,
        own.between.as_ref().expect("staged plan owns scratch"),
        reads,
        writes,
    );
}

pub(super) fn publish_slots(own: &Own, ops: &[Op]) {
    let Some(between) = own.between.as_ref() else {
        return;
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { between.GetGPUVirtualAddress() };
    // (11,000 slots a frame in a street, two descriptors each: on
    // several threads, a slot always on the same one, in the steps'
    // order.)
    let parts = if ops.len() < 256 { 1 } else { 8 };
    // Capture only the free-threaded D3D resource, not Own/HostList.
    // The staged plan owns the same buffer until its submission lands.
    let slot = |op: &Op| {
        if let To::Slot(heap, index) = &op.to {
            crate::descriptor::constant_slot(*heap, *index, between, gpu + op.at, op.len as u32);
        }
    };
    if parts == 1 {
        ops.iter().for_each(slot);
    } else {
        // Eight cheap parallel passes were faster than serially grouping
        // all slots first. Keep each slot on its original lane.
        crate::land::each_under(parts, &|part| {
            for op in ops {
                if let To::Slot(_, index) = &op.to
                    && *index as usize / 4 % parts == part
                {
                    slot(op);
                }
            }
        });
    }
}
