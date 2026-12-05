//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`SCARLETT_CARD_STEPS`, see [`stage`]).

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use super::*;
use crate::shadow::Shadow;

/// The stage (`SCARLETT_CARD_STEPS`; off by default): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `SCARLETT_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(
        || match std::env::var("SCARLETT_CARD_STEPS").ok().as_deref() {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        },
    )
}

/// Opt-in relaxation for fills before a placed copy. It never moves a
/// title-memory copy, splits a submission, or assumes two Shadows alias.
/// All existing holder, mapping and size checks still apply. Off until its
/// native readback regression and a matched run establish the result.
fn front_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_CARD_STEPS_FRONT_FILLS").is_some_and(|v| v == "1")
    })
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`SCARLETT_PLACED_ORDER=1`; off: wherever it stands), and a
/// submission where it does is cut behind the copy's list ([`cut_for`]). Off:
/// the case did not come up once in runs submit-1 to submit-3, so it has only
/// its tests behind it.
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. The whole submission was refused for it, and stood 40 to
/// 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    // The narrower opt-in must not inherit this broader mode's cuts or
    // its permission to move title copies, even if both settings are set.
    if front_fills() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("SCARLETT_PLACED_ORDER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("SCARLETT_PLACED_ORDER"))
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str =
    "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 4 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

/// What `items` of the line write.
pub(super) fn writers<'a>(items: impl IntoIterator<Item = &'a Late>) -> Vec<Writer> {
    let mut out = Vec::new();
    extend_writers(&mut out, items);
    out
}

/// Reuse the relay's landing metadata allocation. The caller has
/// released the preceding landing's owners before filling it again.
pub(super) fn extend_writers<'a>(out: &mut Vec<Writer>, items: impl IntoIterator<Item = &'a Late>) {
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                for &i in &flight.order {
                    for &(_, at, [row, rows, pitch]) in &flight.lists[i].host().deferred().backs {
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                        });
                    }
                }
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
}

/// The destinations of copies done here that have not landed.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(|w| Writer {
        shadow: w.shadow.clone(),
        ..*w
    });
    flying.flat_map(Taken::copied).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies.iter().any(|w| {
                w.from < *at + *len
                    && *at < w.to
                    && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))
            }),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            Step::Plane((at, len), _) => copies
                .iter()
                .any(|w| w.from < at.saturating_add(*len) && *at < w.to),
            _ => false,
        })
    })
}
mod groups;
mod planner;
mod recording;
mod selection;
use planner::*;

mod conflict_diagnostics;
use conflict_diagnostics::*;

mod hazards;
use hazards::*;

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    if stage() == 0 || !relay_exact() || !placed_order() || runs.len() < 2 {
        return None;
    }
    // (Most submissions have none.)
    let first = runs.iter().position(|l| {
        l.deferred()
            .copies
            .iter()
            .any(|s| matches!(s, Step::Placed(_)))
    })?;
    if first + 1 == runs.len() {
        return None;
    }
    let written = line().written.clone();
    blocked_by(&written, runs, false)?;
    let (does, steps) = does_of(&written, runs);
    let mut behind = None;
    if plan(&does, stage(), true, &mut behind) != Err(BEHIND_PLACED) {
        return None;
    }
    let (placed, reader) = behind?;
    let place = |i: usize| {
        runs.iter()
            .position(|l| std::ptr::from_ref::<HostList>(l) as usize == steps[i].0)
    };
    let cut = place(placed)? + 1;
    (place(reader)? >= cut).then_some(cut)
}

/// Whether every page of `[from, to)` can be read (through the kernel:
/// asking Windows walks the page tables, milliseconds in the title's heap).
/// `known`: pages that could be, of the same submission: its fills' places
/// lie eight to a page, and each was read whole to find out.
fn mapped(from: usize, to: usize, known: &mut HashMap<usize, ()>) -> bool {
    const PAGE: usize = 4096;
    (from / PAGE..to.div_ceil(PAGE)).all(|page| {
        use std::collections::hash_map::Entry;
        match known.entry(page) {
            Entry::Occupied(_) => true,
            Entry::Vacant(entry) => {
                let there = read_into((page * PAGE).max(from) as *const u8, &mut [0]);
                if there {
                    entry.insert(());
                }
                there
            }
        }
    })
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// Where the bytes of the fill that is `step` (its list by address, its place
/// in it) go.
fn fill_to(runs: &[&HostList], step: (usize, usize)) -> Option<FillTo> {
    let list = runs
        .iter()
        .find(|l| std::ptr::from_ref::<HostList>(l) as usize == step.0)?;
    match list.deferred().copies.get(step.1)? {
        Step::Fill(_, _, _, to) => to.clone(),
        _ => None,
    }
}
mod step_recorder;
pub(super) use step_recorder::Taken;
use step_recorder::*;

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. `None` if nothing is in the
    /// way or the old wait is due. Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> Option<Taken> {
        if stage() == 0 || !relay_exact() {
            return None;
        }
        let (written, copies) = {
            let line = line();
            if line.written.is_empty() {
                return None;
            }
            (line.written.clone(), copies(&line))
        };
        blocked_by(&written, runs, false)?;
        let taken = if copied_read(&copies, runs) {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, runs)
        };
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                refused(why);
                let _ = why;
                None
            }
        }
    }

    fn take_steps(
        &self,
        written: &[(usize, usize)],
        runs: &[&HostList],
    ) -> Result<Option<Taken>, &'static str> {
        let mut spent = crate::timeline::span("steps on the card: chosen");
        let (does, steps) = does_of(written, runs);
        #[cfg(feature = "diagnostics")]
        let selected =
            submission_plan_observed(&does, stage(), placed_order(), front_fills(), |pair| {
                note_conflict(&does, &steps, runs, pair)
            });
        #[cfg(not(feature = "diagnostics"))]
        let selected = submission_plan(&does, stage(), placed_order(), front_fills());
        let (chosen, front) = selected?;
        if chosen.is_empty() {
            return Ok(None);
        }
        let placed = selection::front_placed(runs, written, &does, &chosen, front)?;
        spent.next("steps on the card: what holds their bytes");
        let selection::Resolved {
            ops,
            mut places,
            end,
        } = selection::resolve(runs, &does, &steps, &chosen, &placed, front)?;
        spent.next("steps on the card: the list");
        let direct = direct_copy(&ops);
        let Some(own) = self.own_list(direct.is_none()) else {
            return Err("no host list or buffer for it");
        };
        let copied = recording::record_ops(&own, &ops, &mut places, end, direct);
        spent.next("steps on the card: the slots");
        recording::publish_slots(&own, &ops);
        let copies = ops
            .iter()
            .filter(|op| matches!(op.to, To::Copy(..)))
            .count();
        DONE[0].fetch_add((ops.len() - copies) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(ops.iter().map(|op| op.len as u64).sum(), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops);
        spent.end();
        if front {
            FRONT_FILLS[1].fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(Taken {
            own,
            steps: chosen.iter().map(|&(i, _)| steps[i]).collect(),
            copied,
        }))
    }

    /// A direct-only prelude does not allocate or retain a staging buffer.
    /// Prefer a compatible pooled list; only a landed owner is reused.
    fn own_list(&self, staged: bool) -> Option<Own> {
        let pooled = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = pool.iter().rposition(|own| own.between.is_some() == staged) {
                Some(pool.swap_remove(i))
            } else {
                pool.pop()
            }
        };
        let allocate = || {
            let buffer = self.uav_buffer(BETWEEN)?;
            if !native_copy_span::fits(&buffer, 0, BETWEEN) {
                return None;
            }
            name(&buffer, || "copies of title memory on the card".into());
            Some(buffer)
        };
        if let Some(mut own) = pooled {
            if staged && own.between.is_none() {
                own.between = Some(allocate()?);
            }
            own.list.reset();
            if !staged {
                own.between = None;
            }
            return Some(own);
        }
        let between = if staged { Some(allocate()?) } else { None };
        let list = self.new_list().ok()?;
        Some(Own { list, between })
    }
}

fn direct_copy(ops: &[Op]) -> Option<Vec<native_copy_span::DirectCopy<'_>>> {
    if !crate::resource::pc_native_profile::enabled() {
        return None;
    }
    let mut copies = Vec::with_capacity(ops.len());
    for op in ops {
        let To::Copy(to, _) = &op.to else {
            return None;
        };
        if !op.from.0.carded() || !to.carded() || op.from.0.in_place() || to.in_place() {
            return None;
        }
        copies.push((
            op.level,
            native_copy_span::prepare_direct(
                &op.from.0.buffer,
                op.from_offset,
                &to.buffer,
                op.to_offset,
                op.len as u64,
            )?,
        ));
    }
    native_copy_span::prepare_batch(copies)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_native_copy_pool_probe() -> Result<(), String> {
    let host = crate::host::made_host().ok_or("native device")?;
    let direct = host.own_list(false).ok_or("direct prelude")?;
    if direct.between.is_some() {
        return Err("direct prelude retained scratch".into());
    }
    direct.list.close();
    let staged = host.own_list(true).ok_or("staged prelude")?;
    if staged
        .between
        .as_ref()
        .is_none_or(|b| !native_copy_span::fits(b, 0, BETWEEN))
    {
        return Err("staged prelude missing buffer".into());
    }
    staged.list.close();
    println!(
        "PC_NATIVE_COPY_POOL_PROBE PASS: direct prelude has no scratch allocation, staged prelude retains 4 MiB"
    );
    Ok(())
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::Buffer(_) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, op.from.0.span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    conflict_line(frames);
    let d = crate::atomic_stats::take_per_frame(&DONE, 1.0, frames);
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (SCARLETT_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
    );
    if front_fills() {
        let f = crate::atomic_stats::take_per_frame(&FRONT_FILLS, 1.0, frames);
        tracing::info!(
            plans_per_frame = f[0],
            recorded_per_frame = f[1],
            alias_refusals_per_frame = f[2],
            "placed-copy front fills (SCARLETT_CARD_STEPS_FRONT_FILLS=1): no title copies moved, no submission cuts"
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let noted = NOTED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!(
                    "done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})",
                    from.0,
                    from.1
                );
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod conflict_profile_tests;

#[cfg(test)]
mod tests;
