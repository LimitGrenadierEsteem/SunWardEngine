//! deferred records.
use super::*;

/// One piece of submission-time work, in recorded order.
pub(super) enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(
        std::sync::Arc<crate::texture::Staging>,
        Option<std::sync::Arc<crate::resource::HostTexture>>,
    ),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
pub(super) struct Deferred {
    /// Destination, source, bytes.
    pub(super) copies: Vec<Step>,
    pub(super) staging_recordings:
        std::collections::HashMap<usize, std::sync::Arc<crate::texture::StagingRecording>>,
    pub(super) uploads: Vec<ID3D12Resource>,
    /// Superseded UAV scratch in COMMON, owned until a closed recording
    /// has completed and the list has successfully reset.
    pub(super) retired_indirect: Vec<(ID3D12Resource, u64)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    pub(super) plane_uploads: Vec<(Chunk, u64)>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    pub(super) upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    // Retain the free-threaded D3D12 interface, not arbitrary IUnknown.
    pub(super) kept: Vec<ID3D12Object>,
    // Canonical IUnknown identities retained for this recording epoch.
    pub(super) kept_ids:
        std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    // Own the host heap wrapper and slot keepers, not merely its COM heap.
    pub(super) descriptor_generations:
        std::collections::BTreeMap<u64, crate::rt_alias::generations::Recording>,
    /// Immutable virtual-heap versions retained through completion and replay.
    pub(super) guest_mappings: std::collections::BTreeMap<
        (u64, u64),
        std::sync::Arc<crate::descriptor::host::GuestMapping>,
    >,
    pub(super) memory_epoch: Option<std::sync::Arc<crate::memory::PageEpoch>>,
    pub(super) descriptor_owners:
        std::collections::BTreeMap<u64, std::sync::Arc<crate::descriptor::host::HostHeap>>,
    /// Texture wrappers named directly by recorded commands, including their
    /// backing tiles. Kept separately from state transitions: aliasing/UAV
    /// barriers and target binding can name a texture without changing state.
    pub(super) texture_copies: std::collections::HashMap<
        usize,
        std::sync::Arc<crate::resource::HostTexture>,
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    // Native SDK buffer leases retain the Shadow wrapper, not just its COM object.
    pub(super) native_buffer_owners:
        std::collections::HashMap<u64, std::sync::Arc<crate::shadow::Shadow>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    pub(super) bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    pub(super) refreshed: std::collections::HashSet<
        (usize, usize, usize),
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    pub(super) gpu_written: std::collections::HashSet<
        (usize, usize, usize),
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    pub(super) filled:
        std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    pub(super) textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    pub(super) backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    pub(super) back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    pub(super) texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    pub(super) budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    pub(super) indirect_readable: usize,
    /// Title memory shaders of this recording were declared to write, through
    /// any host copy of it ([`ShaderSpans`]).
    pub(super) shader_spans: ShaderSpans,
    /// Declarations of shader writes in this recording so far.
    pub(super) shader_marks: u64,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    pub(super) fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    pub(super) fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }
}
