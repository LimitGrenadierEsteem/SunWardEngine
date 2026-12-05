//! heap sync.
use super::*;
#[cfg(windows)]
mod scratch;
#[cfg(windows)]
pub(super) use scratch::Scratch;

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream ScarlettPort 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `SCARLETT_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_in(None);
}

/// Observe raw writes before a recording captures an immutable bindless map.
/// The submission-time pass is too late to change a root SRV already recorded
/// with an older mapping. Never modify that older mapping in place.
#[cfg(windows)]
pub(crate) fn sync_heap_for_recording(heap: &Heap) {
    if heap.host().is_some_and(|host| host.is_virtualized()) {
        sync_heaps_in(Some(std::ptr::from_ref(heap) as usize));
    }
}

#[cfg(windows)]
fn sync_heaps_in(only: Option<usize>) {
    use std::sync::atomic::Ordering::Relaxed;
    if only.is_none() && !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        if only.is_some_and(|selected| selected != at) {
            continue;
        }
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        // The registry guard pins Heap. Tracked::seen and HostHeap::copied
        // are heap-local. Keep the whole take/compare/mirror transaction
        // under this gate, so no recorder sees a partly published round.
        let mut scratch = heap.publication.lock().unwrap_or_else(|e| e.into_inner());
        let frame = crate::frame::current();
        let Scratch { parts, found, make } = &mut *scratch;
        parts.clear();
        make.clear();
        let mut wait = Vec::new();
        let step = u64::from(step);
        // A slot used through a table can also be dynamically indexed. With
        // immutable maps, consuming its write without mirroring it can leave
        // every subsequent snapshot permanently null or stale.
        let defer_tables = !host.is_virtualized();
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        crate::land::each_view(true, before.len().div_ceil(SYNC_AT_A_TIME), &|n| {
            let mut skipped = 0;
            for &index in before.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default() {
                if defer_tables && host.copied_tabled(index, frame) {
                    skipped += 1;
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
            if skipped != 0 {
                of_tables.fetch_add(skipped, Relaxed);
            }
        });
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let began = std::time::Instant::now();
        let taken = written.take(start as usize, end as usize);
        spent[0] += since(began);
        scratch::split_pages(parts, taken, crate::watch::PAGE);
        if parts.is_empty() {
            continue;
        }
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let title_count = heap.desc.count;
        let count = parts.len().div_ceil(SYNC_PAGES);
        if found.len() < count {
            found.resize_with(count, Default::default);
        }
        for slot in &mut found[..count] {
            slot.get_mut().unwrap_or_else(|e| e.into_inner()).reset();
        }
        let found_active = &found[..count];
        crate::land::each_view(true, count, &|n| {
            let mut slot = found_active[n].lock().unwrap_or_else(|e| e.into_inner());
            let scratch::ScanPart {
                out,
                page_bytes,
                changed,
            } = &mut *slot;
            for &(from, to) in parts.chunks(SYNC_PAGES).nth(n).unwrap_or_default() {
                // The page's records are read through the kernel, into a
                // copy: a page the title unmaps meanwhile fails the read
                // where 2,048 reads in place would fault.
                page_bytes.resize(to - from, 0);
                if !crate::host::read_into(from as *const u8, page_bytes) {
                    continue;
                }
                out.pages += 1;
                out.views += u64::from(crate::watch::guarded(from, to));
                out.bytes += (to - from) as u64;
                // Inspect tagged title records even beyond the mirrored portion.
                // Never copy those records into the host's dynamic slots.
                if pressure_on() && !samplers {
                    let first = ((from - start as usize) as u64).div_ceil(step);
                    let end = ((to - start as usize) as u64 / step).min(u64::from(title_count));
                    let floor = first.max(u64::from(host.title_high_water()));
                    for index in (floor..end).rev() {
                        let at = (start + index * step) as usize - from;
                        if page_bytes[at..at + 4] == VIEW_TAG.to_le_bytes() {
                            host.observe_title_slot(index as u32);
                            break;
                        }
                    }
                }
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64)
                    .div_ceil(step)
                    .max(slots.start);
                let Some(records) = page_bytes.get((start + first * step) as usize - from..) else {
                    continue;
                };
                let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                out.looked += count;
                // Only the records that are not the ones last seen
                // there (`host::Copied::changes`).
                changed.clear();
                // SAFETY: the parts are ranges of the heap apart from one
                // another, and only records that lie whole in one are its.
                unsafe {
                    copied.changes(first as u32, &records[..(count * step) as usize], changed)
                };
                for &index in changed.iter() {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if defer_tables && host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if defer_tables
                            && matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED)
                            && host.copied_waits()
                        {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
            }
        });
        drop(copied);
        for part in &mut found[..count] {
            let part = &mut part.get_mut().unwrap_or_else(|e| e.into_inner()).out;
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        crate::land::each_view(true, make.len().div_ceil(SYNC_AT_A_TIME), &|n| {
            for &index in make.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, wait);
        }
        make.clear();
        scratch.trim();
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED
        .iter()
        .zip([pages, looked, mirrored, micros, tabled, later])
    {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT
        .iter()
        .zip([views, bytes, taking, reading, making])
    {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
pub(super) static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
pub(super) const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
pub(super) const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
pub(super) static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
