//! ordering validation.
use super::*;

/// The title's buffer copies that are out of their place in a submission:
/// by what is wrong, bytes and destination: how often, the last source, and
/// (for shader writes) how much was declared.
pub(super) type Misplaced = BTreeMap<(&'static str, usize, usize), (u64, usize, usize)>;
pub(super) static MISPLACED: Mutex<(u64, Misplaced)> = Mutex::new((0, BTreeMap::new()));

/// A submission is about to be prepared: its title buffer copies are done on
/// the CPU then, all of them before the first of its draws runs. Where that
/// is not the order of its lists: what an earlier draw of it reads of the
/// destination, or shaders of it write there, or an earlier copy of it put
/// there for what lies between; and a source that shaders of it write first.
pub(in crate::host) fn order(runs: &[&HostList]) {
    let (mut read, mut written, mut copied): (
        Vec<(usize, usize)>,
        Vec<(usize, usize)>,
        Vec<(usize, usize)>,
    ) = (Vec::new(), Vec::new(), Vec::new());
    let meets = |all: &[(usize, usize)], from: usize, to: usize| {
        all.iter().rev().find(|r| r.0 < to && from < r.1).copied()
    };
    let mut misplaced = MISPLACED.lock().unwrap_or_else(|e| e.into_inner());
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                Step::Refresh(_, at, len) => read.push((*at, *at + *len)),
                Step::GpuWrite(_, at, len) => written.push((*at, *at + *len)),
                &Step::Copy(dst, src, len) => {
                    let mut say = |what: &'static str, range: (usize, usize)| {
                        let e = misplaced.1.entry((what, len, dst)).or_default();
                        *e = (e.0 + 1, src, range.1 - range.0);
                    };
                    if let Some(r) = meets(&written, src, src + len) {
                        say(
                            "its source is declared written earlier in the submission",
                            r,
                        );
                    }
                    if let Some(r) = meets(&written, dst, dst + len) {
                        say(
                            "its destination is declared written earlier in the submission",
                            r,
                        );
                    }
                    if let Some(r) = meets(&copied, dst, dst + len) {
                        say("its destination is copied to earlier in the submission", r);
                    } else if let Some(r) = meets(&read, dst, dst + len) {
                        say("its destination is read earlier in the submission", r);
                    }
                    copied.push((dst, dst + len));
                }
                _ => {}
            }
        }
    }
    let now = now_ms();
    if now < misplaced.0 + 4000 {
        return;
    }
    misplaced.0 = now;
    let mut all: Vec<_> = std::mem::take(&mut misplaced.1).into_iter().collect();
    all.sort_by_key(|(_, e)| std::cmp::Reverse(e.0));
    let mut kinds: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for ((what, len, _), (n, ..)) in &all {
        let e = kinds.entry(what).or_default();
        *e = (e.0 + n, e.1 + n * *len as u64);
    }
    for (what, (n, bytes)) in kinds {
        tracing::warn!("up-copy check, copies out of place: {n} ({bytes} bytes): {what}");
    }
    for ((what, len, dst), (n, src, declared)) in all.into_iter().take(16) {
        tracing::warn!(
            "up-copy check, a copy out of place: {n} times {len:#x} bytes from {src:#x} to {dst:#x}: {what} ({declared:#x} bytes there)"
        );
    }
}
