//! known ranges.
use super::*;

/// Of a copy: the ranges shaders were declared to write (joined), and the
/// frame each piece was last fetched in.
#[derive(Default)]
pub(super) struct Known {
    pub(super) declared: Vec<(usize, usize)>,
    pub(super) fetched: HashMap<usize, u64>,
}

pub(super) static KNOWN: Mutex<BTreeMap<u64, Known>> = Mutex::new(BTreeMap::new());

/// Offsets `[from, to)` of a copy were declared as written.
pub(in crate::host) fn declared(copy: u64, from: usize, to: usize) {
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.entry(copy).or_default();
    if !known.declared.iter().any(|r| r.0 <= from && to <= r.1) {
        crate::intervals::insert(&mut known.declared, (from, to));
    }
}

/// A piece from offset `at` on of a copy was fetched.
pub(in crate::host) fn fetched(copy: u64, at: usize) {
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    known
        .entry(copy)
        .or_default()
        .fetched
        .insert(at / PIECE, crate::frame::current());
}

pub(super) fn known(copy: u64, at: usize) -> String {
    let all = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let Some(known) = all.get(&copy) else {
        return "no shader was declared to write the buffer".into();
    };
    if !touches(&known.declared, at, at + 4) {
        return "never declared as written there".into();
    }
    // (Fetched pieces begin where title memory's do; the copy may begin
    // inside one.)
    let last = [at / PIECE, (at / PIECE).saturating_sub(1)]
        .iter()
        .filter_map(|p| known.fetched.get(p))
        .max()
        .copied();
    match last {
        Some(frame) => format!(
            "declared; last fetched {} frames ago",
            crate::frame::current().saturating_sub(frame)
        ),
        None => "declared; never fetched".into(),
    }
}
