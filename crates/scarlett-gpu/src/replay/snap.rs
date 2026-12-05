//! One frame written down: what its submissions run, what the card's
//! memory held at its start, and what the CPU put into memory both see
//! before each submission.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::os::windows::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::gpu::{self, Seen, Worker};
use super::record::{At, Heap, Ours, Recorder, Res, lock, not_recorded_calls, read};
use super::states::{COMMON, COPY_SOURCE, Change, States};
use super::wire::{
    self, ALL, Cmd, Content, Delta, Loc, MISSING, NONE, Place, Slot, Va, ZERO, slot,
};

type Fault = Box<dyn std::error::Error + Send + Sync>;

/// A read-back buffer contents go through, and how many there are.
const STAGING: u64 = 256 << 20;
const STAGINGS: usize = 4;
/// The most of a buffer in one piece.
const PIECE: u64 = 32 << 20;
/// What the CPU changes is kept in units of.
const PAGE: usize = 4096;
/// What one thread compares at a time.
const CHUNK: usize = 1 << 20;
/// Frames waited, at the most, for one whose lists are all recorded.
const PATIENCE: u64 = 100;

#[derive(Default)]
enum Stage {
    #[default]
    Waiting,
    /// Lists are recorded, since this many presents.
    Armed(u64),
    Capturing(Box<Capture>),
    Done,
}

/// Where the recorder is.
#[derive(Default)]
pub(super) struct Phase {
    presents: u64,
    stage: Stage,
    /// Submissions of this frame so far, and lists among them that were not
    /// recorded.
    submits: u32,
    missing: u32,
}

impl Phase {
    pub(super) fn done(&self) -> bool {
        matches!(self.stage, Stage::Done)
    }
}

/// A submission to a queue other than the drawing one: left out.
pub(super) fn other_queue(r: &Recorder, lists: u32) {
    if r.watching.load(Ordering::SeqCst) {
        r.problem_times(
            "lists sent to a queue other than the drawing one are not in the capture",
            u64::from(lists),
        );
    }
}

/// A submission to the drawing queue, made by `go`.
pub(super) fn submit(
    r: &Recorder,
    queue: &ID3D12CommandQueue,
    lists: &[*mut std::ffi::c_void],
    go: impl FnOnce(),
) {
    let mut phase = lock(&r.submits);
    type Closed = (Option<Arc<Vec<u8>>>, Arc<Vec<Change>>);
    let closed: Vec<Option<Closed>> = lists
        .iter()
        .map(|&p| r.list(p).and_then(|l| l.closed()))
        .collect();
    phase.submits += 1;
    let whole = |c: &Option<Closed>| c.as_ref().is_some_and(|c| c.0.is_some());
    phase.missing += lists
        .iter()
        .zip(&closed)
        .filter(|(p, c)| !whole(c) && r.knows(**p))
        .count() as u32;
    if let Stage::Capturing(c) = &mut phase.stage {
        let commands: Vec<Option<Arc<Vec<u8>>>> = closed
            .iter()
            .map(|c| c.as_ref().and_then(|c| c.0.clone()))
            .collect();
        let _ours = Ours::new();
        if let Err(e) = c.submit(r, queue, &commands) {
            stop(r, &mut phase, &*e);
        }
    }
    go();
    let mut states = lock(&r.states);
    for change in closed.iter().flatten().flat_map(|c| c.1.iter()) {
        states.change(change);
    }
    states.decay();
}

/// The capture failed.
fn stop(r: &Recorder, phase: &mut Phase, e: &(dyn std::error::Error + Send + Sync)) {
    tracing::error!("frame recorder: the capture failed: {e}");
    let _ = std::fs::write(r.folder.join("failed.txt"), e.to_string());
    phase.stage = Stage::Done;
    r.watching.store(false, Ordering::SeqCst);
    r.arm(false);
    let held = std::mem::take(&mut *lock(&r.held));
    drop(held);
}

pub(super) fn present(r: &Recorder, texture: &ID3D12Resource, state: u32) {
    let mut phase = lock(&r.submits);
    phase.presents += 1;
    let presents = phase.presents;
    let (submits, missing) = (
        std::mem::take(&mut phase.submits),
        std::mem::take(&mut phase.missing),
    );
    let mut finished = None;
    match &mut phase.stage {
        Stage::Waiting => {
            let due = match r.settings.at {
                At::Seconds(s) => r.began.elapsed().as_secs_f64() >= s,
                At::Frame(f) => presents >= f,
                At::Trigger => false,
            };
            if due || r.settings.folder.join("go").exists() {
                tracing::info!(presents, "frame recorder: lists are recorded from now on");
                r.arm(true);
                phase.stage = Stage::Armed(presents);
            }
        }
        Stage::Armed(since) => {
            let waited = presents - *since;
            let whole = submits > 0 && missing == 0;
            if waited >= 2 && (whole || waited > PATIENCE) {
                if !whole {
                    r.problem("no frame was found whose lists were all recorded");
                }
                tracing::info!(
                    presents,
                    waited,
                    "frame recorder: the next frame is captured"
                );
                match Capture::new(r) {
                    Ok(c) => phase.stage = Stage::Capturing(Box::new(c)),
                    Err(e) => stop(r, &mut phase, &*e),
                }
            }
        }
        Stage::Capturing(c) if c.started => {
            let _ours = Ours::new();
            let done = c.present(r, texture, state).and_then(|()| {
                if c.frame < r.settings.frames {
                    return Ok(false);
                }
                c.finish(r)?;
                Ok(true)
            });
            match done {
                Ok(false) => {}
                Ok(true) => {
                    r.watching.store(false, Ordering::SeqCst);
                    r.arm(false);
                    if let Stage::Capturing(c) = std::mem::replace(&mut phase.stage, Stage::Done) {
                        finished = Some((c, std::mem::take(&mut *lock(&r.held))));
                    }
                }
                Err(e) => stop(r, &mut phase, &*e),
            }
        }
        // A frame without a submission: the next one.
        Stage::Capturing(_) | Stage::Done => {}
    }
    drop(phase);
    // What was kept alive goes without a lock held.
    drop(finished);
}

/// What a submission reads of buffers, by id: parts of them (copied from),
/// or all (read some other way).
#[derive(Default)]
struct Reads {
    all: HashSet<u32>,
    parts: HashMap<u32, Vec<(u64, u64)>>,
}

impl Reads {
    fn note(&mut self, cmds: &[Cmd]) {
        let (all, parts) = (&mut self.all, &mut self.parts);
        let mut whole = |va: &Va| {
            if let Va::At { res, .. } = va {
                all.insert(*res);
            }
        };
        for c in cmds {
            match c {
                Cmd::RootView { va, .. }
                | Cmd::IndexBuffer {
                    view: Some((va, _, _)),
                } => whole(va),
                Cmd::VertexBuffers {
                    views: Some(views), ..
                } => views.iter().for_each(|(va, _, _)| whole(va)),
                Cmd::Indirect { args, count, .. } => {
                    for res in [*args, *count] {
                        whole(&Va::At { res, offset: 0 });
                    }
                }
                Cmd::CopyResource { src, .. } => whole(&Va::At {
                    res: *src,
                    offset: 0,
                }),
                Cmd::CopyBuffer {
                    src, src_at, len, ..
                } => parts.entry(*src).or_default().push((*src_at, src_at + len)),
                Cmd::CopyTexture {
                    src:
                        Loc::Placed {
                            res,
                            offset,
                            size,
                            pitch,
                            ..
                        },
                    ..
                } => {
                    // At the most: compressed formats have fewer rows.
                    let len = u64::from(*pitch) * u64::from(size[1]) * u64::from(size[2].max(1));
                    parts.entry(*res).or_default().push((*offset, offset + len));
                }
                _ => {}
            }
        }
    }

    /// The whole pages read of a buffer of `size` bytes; `viewed` by a
    /// descriptor, all of it is.
    fn pages(&self, id: u32, size: usize, viewed: bool) -> Vec<(usize, usize)> {
        if viewed || self.all.contains(&id) {
            return vec![(0, size)];
        }
        let Some(parts) = self.parts.get(&id) else {
            return Vec::new();
        };
        let mut pages: Vec<(usize, usize)> = parts
            .iter()
            .map(|&(from, to)| {
                (
                    from as usize / PAGE * PAGE,
                    (to as usize).next_multiple_of(PAGE).min(size),
                )
            })
            .filter(|(from, to)| from < to)
            .collect();
        pages.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (from, to) in pages {
            match out.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => out.push((from, to)),
            }
        }
        out
    }
}

/// A buffer the CPU sees.
struct CpuBuffer {
    id: u32,
    /// Held by the recorder, not by this.
    res: std::mem::ManuallyDrop<ID3D12Resource>,
    /// Where it is read: its mapping, or the read-back copy of it.
    live: *const u8,
    // External CPU-visible resources may not have a lifetime mapping yet.
    _mapping: Option<crate::memory::read_mapping::ReadMapping>,
    /// The read-back buffer and the offset in it, for one that is slow to
    /// read.
    through: Option<(usize, u64)>,
    size: usize,
    /// What it held at the submission before (zeros before the first).
    kept: Vec<u8>,
}

// SAFETY: the mapping is of a buffer the struct holds.
unsafe impl Send for CpuBuffer {}
// SAFETY: as above; the mapping is only read.
unsafe impl Sync for CpuBuffer {}

struct Capture {
    worker: Worker,
    others: Vec<Worker>,
    started: bool,
    frame: u32,
    states: States,
    idle: HashSet<u32>,
    heaps: Vec<(Arc<Heap>, Vec<(u32, u32, Slot)>)>,
    contents: Vec<Content>,
    buffers: Vec<CpuBuffer>,
    known: HashSet<u32>,
    /// Resources descriptors name, or named during the frame.
    viewed: HashSet<u32>,
    /// Read-back buffers for the slow ones: the buffer, its mapping, size,
    /// and how much of it is taken.
    blocks: Vec<(ID3D12Resource, usize, u64, u64)>,
    deltas: File,
    delta_at: AtomicU64,
    lists: Vec<Arc<Vec<u8>>>,
    submits: Vec<wire::Submit>,
    presents: Vec<wire::Present>,
    present_file: File,
    present_at: u64,
    calls: Vec<(String, u64)>,
    began: Instant,
    took: BTreeMap<&'static str, std::time::Duration>,
}

mod buffer_updates;
mod serialization;
mod setup;
mod snapshot_resources;
mod submission;

/// A part of a resource in a read-back buffer, `at` bytes in.
struct Piece {
    res: Arc<Res>,
    first: u64,
    count: u32,
    len: u64,
    at: u64,
}

/// Records the copies of `pieces` into `to`. Textures are moved to a state
/// they can be copied from and back.
fn copy_out(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    states: &States,
    pieces: &[Piece],
    to: &ID3D12Resource,
) {
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let mut seen = HashSet::new();
    for p in pieces.iter().filter(|p| !p.res.is_buffer()) {
        if !seen.insert(p.res.id) {
            continue;
        }
        let from = states.get(p.res.id).unwrap_or(vec![COMMON]);
        // From the common state a texture is promoted by the copy.
        let to: Vec<u32> = from
            .iter()
            .map(|&s| {
                if s == COMMON || s & COPY_SOURCE != 0 {
                    s
                } else {
                    COPY_SOURCE
                }
            })
            .collect();
        gpu::moves(&p.res.object(), &from, &to, &mut before);
        gpu::moves(&p.res.object(), &to, &from, &mut after);
    }
    // SAFETY: an open list; live resources.
    unsafe {
        if !before.is_empty() {
            list.ResourceBarrier(&before);
        }
        for p in pieces {
            let object = p.res.object();
            if p.res.is_buffer() {
                list.CopyBufferRegion(to, p.at, &*object, p.first, p.len);
                continue;
            }
            let (all, _) =
                gpu::footprints(device, &gpu::to_desc(&p.res.desc), p.first as u32, p.count);
            for (i, mut f) in all.into_iter().enumerate() {
                f.Offset += p.at;
                list.CopyTextureRegion(
                    &gpu::placed_location(to, f),
                    0,
                    0,
                    0,
                    &gpu::sub_location(&object, p.first as u32 + i as u32),
                    None,
                );
            }
        }
        if !after.is_empty() {
            list.ResourceBarrier(&after);
        }
    }
}

/// Records the copy of a texture's subresource, in `state`, into `to`.
pub(super) fn read_sub(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
    state: u32,
    to: &ID3D12Resource,
    f: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let there = state == COMMON || state & COPY_SOURCE != 0;
    // SAFETY: an open list; live resources.
    unsafe {
        if !there {
            list.ResourceBarrier(&[gpu::transition(texture, ALL, state, COPY_SOURCE)]);
        }
        list.CopyTextureRegion(
            &gpu::placed_location(to, f),
            0,
            0,
            0,
            &gpu::sub_location(texture, sub),
            None,
        );
        if !there {
            list.ResourceBarrier(&[gpu::transition(texture, ALL, COPY_SOURCE, state)]);
        }
    }
}

/// A slot as it goes into the file: a constant buffer view's address as
/// buffer and offset.
fn resolved(r: &Recorder, mut s: Slot) -> Slot {
    let kind = i32::from_le_bytes([s.desc[4], s.desc[5], s.desc[6], s.desc[7]]);
    if s.kind == slot::SRV
        && s.described != 0
        && kind == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0
    {
        r.problem("views of acceleration structures are null in the capture");
        return Slot {
            kind: slot::SRV,
            ..Slot::EMPTY
        };
    }
    if s.kind == slot::CBV && s.described != 0 {
        match r.va(s.address()) {
            Va::At { res, offset } => {
                s.res = res;
                s.set_address(offset);
            }
            Va::Null {} => {}
            Va::Unknown { .. } => {
                // Its buffer is gone: nothing may read it.
                s = Slot {
                    kind: slot::CBV,
                    ..Slot::EMPTY
                };
            }
        }
    }
    s
}

/// The slots as runs of equal ones, empty ones left out.
fn runs_of(r: &Recorder, all: &[Slot]) -> Vec<(u32, u32, Slot)> {
    let mut runs: Vec<(u32, u32, Slot)> = Vec::new();
    for (i, s) in all.iter().enumerate() {
        if s.kind == slot::EMPTY {
            continue;
        }
        match runs.last_mut() {
            Some((first, n, same)) if *first + *n == i as u32 && same == s => *n += 1,
            _ => runs.push((i as u32, 1, *s)),
        }
    }
    for run in &mut runs {
        run.2 = resolved(r, run.2);
    }
    runs
}

/// Whether all bytes are zero.
fn zero(bytes: &[u8]) -> bool {
    // SAFETY: any bytes are a number.
    let (a, b, c) = unsafe { bytes.align_to::<u128>() };
    a.iter().chain(c).all(|&x| x == 0) && b.iter().all(|&x| x == 0)
}

fn write_at(file: &File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = file.seek_write(bytes, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        at += n as u64;
    }
    Ok(())
}

/// Compares `len` bytes at `live` with those at `kept`, page by page, brings
/// the changed ones in `kept` up to date, and answers their runs.
///
/// # Safety
/// Both are `len` bytes; `kept` is the caller's alone.
unsafe fn changed_runs(live: *const u8, kept: *mut u8, len: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < len {
        let n = PAGE.min(len - at);
        // SAFETY: the caller's.
        unsafe {
            let same = std::slice::from_raw_parts(live.add(at), n)
                == std::slice::from_raw_parts(kept.add(at), n);
            if !same {
                std::ptr::copy_nonoverlapping(live.add(at), kept.add(at), n);
                match runs.last_mut() {
                    Some(last) if last.1 == at => last.1 = at + n,
                    _ => runs.push((at, at + n)),
                }
            }
        }
        at += n;
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_are_found_by_page() {
        let mut live = vec![0u8; 5 * PAGE + 100];
        let mut kept = live.clone();
        let find = |live: &[u8], kept: &mut [u8]| {
            // SAFETY: two arrays of one length.
            unsafe { changed_runs(live.as_ptr(), kept.as_mut_ptr(), live.len()) }
        };
        assert!(find(&live, &mut kept).is_empty());
        live[PAGE + 5] = 1;
        live[2 * PAGE] = 2;
        live[5 * PAGE + 99] = 3;
        assert_eq!(
            find(&live, &mut kept),
            [(PAGE, 3 * PAGE), (5 * PAGE, 5 * PAGE + 100)]
        );
        assert_eq!(live, kept);
        assert!(find(&live, &mut kept).is_empty());
    }

    #[test]
    fn what_a_submission_reads() {
        let mut reads = Reads::default();
        let part = |from, len| Cmd::CopyBuffer {
            dst: 9,
            dst_at: 0,
            src: 1,
            src_at: from,
            len,
        };
        reads.note(&[
            part(100, 50),
            part(4000, 200),
            part(20_000, 1),
            Cmd::CopyTexture {
                dst: Loc::Sub { res: 9, sub: 0 },
                at: [0; 3],
                src: Loc::Placed {
                    res: 2,
                    offset: 4096,
                    format: 28,
                    size: [16, 16, 1],
                    pitch: 256,
                },
                part: None,
            },
            Cmd::Indirect {
                signature: 1,
                most: 1,
                args: 3,
                at: 8,
                count: 0,
                count_at: 0,
            },
            Cmd::RootView {
                graphics: true,
                kind: slot::CBV,
                param: 0,
                va: Va::At { res: 4, offset: 5 },
            },
        ]);
        assert_eq!(reads.pages(1, 1 << 20, false), [(0, 8192), (16384, 20480)]);
        assert_eq!(
            reads.pages(1, 20_100, false),
            [(0, 8192), (16384, 20_100)],
            "its end"
        );
        assert_eq!(reads.pages(2, 1 << 20, false), [(4096, 8192)]);
        assert_eq!(reads.pages(3, 100, false), [(0, 100)]);
        assert_eq!(reads.pages(4, 100, false), [(0, 100)]);
        assert_eq!(
            reads.pages(5, 100, true),
            [(0, 100)],
            "a descriptor names it"
        );
        assert!(reads.pages(5, 100, false).is_empty() && reads.pages(9, 100, false).is_empty());
    }

    #[test]
    fn zeros() {
        assert!(zero(&[]));
        assert!(zero(&[0; 1001]));
        for i in [0, 7, 500, 1000] {
            let mut b = [0u8; 1001];
            b[i] = 1;
            assert!(!zero(&b));
        }
    }
}
