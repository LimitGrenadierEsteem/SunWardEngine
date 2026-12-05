//! Where identical runs of a frame part: every list is run several times
//! from the very same memory (what the frame writes is put back before each,
//! and everything before it was run once), so what differs after it was made
//! different by it; then the first command of the list that does so, by
//! halving the list. The state after the last run is what the rest goes on
//! from, so each finding is a root, not a consequence.

use super::*;

/// A part of memory compared as one.
const PIECE: usize = 64 << 10;

/// Where a run's contents come down: for each resource (and subresource) the
/// frame writes, its place in read-back memory.
pub(super) struct Reader {
    blocks: Vec<(ID3D12Resource, usize)>,
    pub(super) parts: Vec<Part>,
}

#[derive(Clone)]
pub(super) struct Part {
    pub(super) id: u32,
    /// `None` for a buffer.
    sub: Option<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    block: usize,
    at: u64,
    pub(super) len: u64,
}

/// One way to run commands `from..to` of a list.
struct Unit<'a> {
    submit: usize,
    cmds: &'a [Cmd],
    from: usize,
    to: usize,
    /// With the copies of what the CPU wrote before the submission.
    delta: bool,
}

/// What differed between runs: part and piece.
type Pieces = Vec<(usize, usize)>;

/// What to look at.
#[derive(Clone, Debug)]
pub struct Search {
    /// Runs of each list.
    pub runs: u32,
    /// Only these lists (the others are run once).
    pub lists: Option<(u32, u32)>,
    /// Roots looked for in one list.
    pub roots: u32,
    /// A full wait after each command.
    pub wait_all: bool,
    /// Experiments on the frame.
    pub options: Options,
}

mod comparison;
mod inspection;
mod readback;
mod search;
mod state_tracking;
mod trials;
mod view_inspection;

impl Reader {
    fn bytes(&self, p: &Part) -> &[u8] {
        // SAFETY: a part of a mapped block; copies into it have run.
        unsafe {
            std::slice::from_raw_parts(
                (self.blocks[p.block].1 + p.at as usize) as *const u8,
                p.len as usize,
            )
        }
    }
}
