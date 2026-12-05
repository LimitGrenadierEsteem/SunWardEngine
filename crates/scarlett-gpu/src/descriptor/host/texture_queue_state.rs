//! texture queue state.
use super::*;

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Waiting {
    /// The frame from which the slot is due.
    pub(super) due: u64,
    /// The frame it was written in.
    pub(super) written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    pub(super) write: u64,
    pub(super) index: u32,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    pub(super) looks: u8,
    pub(super) partly_mapped: bool,
    pub(super) has_recheck: bool,
}

impl Waiting {
    pub(super) fn uploaded(&self) -> bool {
        self.partly_mapped || self.has_recheck
    }
}

/// Address, byte length, fingerprint, unchanged looks, and upload frame.
pub(super) type CheckedTexture = (u64, u64, u64, u8, u64);

/// A snapshot of the due writes. Sorting it does not need the queue lock.
#[derive(Default)]
pub(super) struct DueTextures {
    pub(super) again: Vec<(u32, u64)>,
    pub(super) fresh: Vec<(u32, u64)>,
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    pub(super) entries: Vec<Waiting>,
    /// Each slot points to its position in entries. Swap-removal repairs
    /// the position of the entry moved into the gap.
    pub(super) by_slot: HashMap<u32, usize>,
    /// Upload metadata is needed for individual slots, outside full scans.
    pub(super) partial_bytes: HashMap<u32, u64>,
    pub(super) rechecks: HashMap<u32, CheckedTexture>,
    pub(super) writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    pub(super) held: BTreeMap<u32, u64>,
}
