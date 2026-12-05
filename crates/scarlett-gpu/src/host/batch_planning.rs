//! batch planning.
use super::*;
mod spans;
pub(super) use spans::{FrontPlan, WrittenPlan, fold_touches, join_keys};
#[cfg(test)]
pub(super) use spans::{front_spans, written_spans};

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
pub(super) struct Batch {
    pub(super) refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    pub(super) index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    pub(super) textures:
        std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Those due ([`Batch::refresh_textures`]).
    pub(super) due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    pub(super) placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    pub(super) fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    pub(super) ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    pub(super) front: bool,
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`SCARLETT_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
pub(super) fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_REFRESH_AHEAD").is_none_or(|v| v != "0")
            && wide_refresh()
            && crate::watch::light()
    })
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`SCARLETT_REFRESH_FRONT=1`, and with
/// `SCARLETT_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
pub(super) fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes()
        && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("SCARLETT_REFRESH_FRONT")))
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
pub(super) const WIDE_PLAN_STEPS: usize = 4096;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
pub(super) struct ListFront {
    /// The copies it touches, in the order of their first touch, each with
    /// the span its refreshes cover before the list's first write of it by
    /// shaders (`usize::MAX, 0`: none) and whether it writes it: what
    /// [`join_fronts`] takes.
    pub(super) copies: Vec<(usize, usize, usize, bool)>,
    /// A copy the list refreshes, by address.
    pub(super) shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The textures to bring up to date, in order.
    pub(super) textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// Keep first occurrence order and deduplicate by allocation identity, not
/// by content: two equal objects may belong to different GPU resources.
pub(super) fn push_staging_once<T>(
    keys: &mut ByCopy<()>,
    out: &mut Vec<std::sync::Arc<T>>,
    staging: &std::sync::Arc<T>,
) {
    if keys
        .insert(std::sync::Arc::as_ptr(staging) as usize, ())
        .is_none()
    {
        out.push(staging.clone());
    }
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
pub(super) fn list_front(steps: &[Step], textures: bool) -> ListFront {
    let mut shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let mut refreshed: ByCopy<()> = ByCopy::default();
    let mut staged_keys: ByCopy<()> = ByCopy::default();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if refreshed.insert(key, ()).is_none() {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        Step::Texture(staging, ..) if textures => {
            // The submission already deduplicates these by Arc identity in
            // texture_due. Avoid duplicate Arc clones before joining lists.
            push_staging_once(&mut staged_keys, &mut staged, staging);
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront {
        copies,
        shadows,
        textures: staged,
    }
}

/// [`join_keys`] of the lists' parts, with their copies.
pub(super) fn join_fronts(
    fronts: Vec<ListFront>,
    parts: &[usize],
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    let keys = join_keys(fronts.iter().map(|f| f.copies.as_slice()), parts);
    let mut shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
    for front in fronts {
        for (key, shadow) in front.shadows {
            shadows.entry(key).or_insert(shadow);
        }
    }
    keys.into_iter()
        .filter_map(|(key, from, to)| Some((shadows.remove(&key)?, from, to)))
        .collect()
}
