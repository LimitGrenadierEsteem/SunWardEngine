//! Flight-owned immutable texture uploads. Each occurrence gets its own
//! command allocator/list; neither a later refresh nor a replay can mutate
//! the source or reset the allocator while this flight uses it.
use super::*;
use crate::memory_reservation::{Budget, Lease};
use crate::resource::HostTexture;
use crate::texture::Staging;
use std::collections::HashSet;
use std::sync::Arc;

const ALIGN: u64 = 512;
const MIN_CHUNK: u64 = 256 << 10;
const PER_FLIGHT: u64 = 32 << 20;
const GLOBAL: u64 = 128 << 20;
static CREDIT: Budget = Budget::new();

#[derive(Default)]
pub(super) struct Uploads {
    chunks: Vec<SnapshotChunk>,
    commands: Vec<Prelude>,
    textures: Vec<Arc<HostTexture>>,
    bytes: u64,
    limit: u64,
}
struct SnapshotChunk {
    chunk: Chunk,
    size: u64,
    used: u64,
    _credit: Lease<'static>,
}
struct Source {
    buffer: ID3D12Resource,
    offset: u64,
    data: *mut u8,
}

fn aligned_range(used: u64, bytes: u64, capacity: u64) -> Option<(u64, u64)> {
    if bytes == 0 {
        return None;
    }
    let at = used.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(bytes)?.checked_next_multiple_of(ALIGN)?;
    (end <= capacity).then_some((at, end))
}

fn chunk_size(bytes: u64, remaining: u64) -> Option<u64> {
    let aligned = bytes.checked_next_multiple_of(ALIGN)?;
    if aligned == 0 || aligned > remaining {
        return None;
    }
    let preferred = aligned.checked_next_power_of_two()?.max(MIN_CHUNK);
    Some(if preferred <= remaining {
        preferred
    } else {
        aligned
    })
}

impl Uploads {
    pub(super) fn new(available: u64) -> Self {
        Self {
            chunks: Vec::new(),
            commands: Vec::new(),
            textures: Vec::new(),
            bytes: 0,
            limit: available.min(PER_FLIGHT),
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn append_resources(&self, out: &mut Vec<ID3D12Resource>) {
        out.extend(self.chunks.iter().map(|c| c.chunk.buffer.clone()));
        out.extend(self.textures.iter().map(|t| t.texture.clone()));
    }

    fn reserve(&mut self, host: &Host, bytes: u64) -> Option<Source> {
        if let Some(chunk) = self.chunks.last_mut()
            && let Some((at, end)) = aligned_range(chunk.used, bytes, chunk.size)
        {
            chunk.used = end;
            return Some(Source {
                buffer: chunk.chunk.buffer.clone(),
                offset: at,
                // SAFETY: reservation lies inside this persistent mapping.
                data: unsafe { (chunk.chunk.data as *mut u8).add(at as usize) },
            });
        }
        let size = chunk_size(bytes, self.limit.saturating_sub(self.bytes))?;
        // Never bypass the runtime's existing physical and shared-memory
        // admission rules just because this is an optional repair.
        if crate::residency::pressured() || !crate::residency::allow_speculative_allocation(size) {
            return None;
        }
        let credit = CREDIT.reserve(size, GLOBAL)?;
        let _admission = crate::residency::reserve_fresh_staging(host, size, true)?;
        let chunk = take_chunk(host, size)?;
        let (_, end) = aligned_range(0, bytes, size).expect("new snapshot chunk fits");
        let source = Source {
            buffer: chunk.buffer.clone(),
            offset: 0,
            data: chunk.data as *mut u8,
        };
        self.chunks.push(SnapshotChunk {
            chunk,
            size,
            used: end,
            _credit: credit,
        });
        self.bytes += size;
        Some(source)
    }

    pub(super) fn list<'a>(&'a mut self, host: &'a Host) -> ListUploads<'a> {
        ListUploads {
            owner: self,
            host,
            pending: Vec::new(),
            seen: HashSet::new(),
            command: None,
            unavailable: false,
        }
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        // A synchronous submit owns this until its checked wait, and a
        // late submit moves it into the Flight until verified retirement.
        // Destroy command lists before reusing any recorded source.
        self.commands.clear();
        for SnapshotChunk {
            chunk,
            size,
            _credit,
            ..
        } in self.chunks.drain(..)
        {
            give_chunks(vec![(chunk, size)]);
            drop(_credit);
        }
    }
}

pub(super) struct ListUploads<'a> {
    owner: &'a mut Uploads,
    host: &'a Host,
    pending: Vec<(Arc<Staging>, Arc<HostTexture>)>,
    seen: HashSet<u64>,
    command: Option<Prelude>,
    unavailable: bool,
}
impl ListUploads<'_> {
    pub(super) fn add(&mut self, staging: &Arc<Staging>, copy: &Arc<HostTexture>) {
        // Moving two different versions of one texture ahead of the same
        // native list cannot preserve an intra-list write/read dependency.
        // Retain the first read; a later version remains dirty for the
        // next list. This is intentionally a list-boundary repair.
        if self.seen.insert(copy.serial) {
            self.pending.push((staging.clone(), copy.clone()));
        }
    }

    /// Close a title-memory epoch before a Copy/Run/Placed changes it.
    /// With no candidates this leaves the legacy refresh path untouched.
    pub(super) fn flush(&mut self, batch: &mut Batch) {
        if self.pending.is_empty() {
            return;
        }
        batch.refresh_textures();
        let mut pending = std::mem::take(&mut self.pending);
        for (staging, copy) in pending.drain(..) {
            if !staging.prelude_due() || self.unavailable {
                continue;
            }
            let Some(source) = self.owner.reserve(self.host, staging.prelude_bytes()) else {
                // Refused optional repair: retain dirty for the next
                // eligible list (or the existing inline path).
                continue;
            };
            if self.command.is_none() {
                let Some((allocator, list)) = self.host.make_prelude() else {
                    self.unavailable = true;
                    continue;
                };
                // SAFETY: this pair has never been submitted.
                if let Err(e) = unsafe {
                    allocator
                        .Reset()
                        .and_then(|()| list.Reset(&allocator, None))
                } {
                    fail(format_args!("texture upload prelude did not reset ({e})"));
                }
                self.command = Some((allocator, list));
            }
            let list = &self.command.as_ref().expect("opened texture prelude").1;
            let copied = staging.snapshot_prelude(|data, bytes| {
                // SAFETY: source reservation is disjoint and large enough,
                // staging's lock excludes concurrent CPU writers. The
                // allocation remains leased through the submission fence.
                unsafe { std::ptr::copy_nonoverlapping(data, source.data, bytes) };
                let real = D3D12_RESOURCE_STATES(copy.state.load(Ordering::Relaxed) as i32);
                let dest = D3D12_RESOURCE_STATE_COPY_DEST;
                // Restore the exact prior state before the existing state
                // prelude runs. No change to its twin/transition model.
                // SAFETY: live resources and an open, private command list.
                unsafe {
                    if real != dest {
                        list.ResourceBarrier(&[transition(&copy.texture, real, dest)]);
                    }
                    staging.record_prelude_regions(
                        list,
                        &copy.texture,
                        &source.buffer,
                        source.offset,
                    );
                    if real != dest {
                        list.ResourceBarrier(&[transition(&copy.texture, dest, real)]);
                    }
                }
                true
            });
            if copied {
                self.owner.textures.push(copy);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexUploads, 1);
            }
        }
        self.pending = pending;
    }

    pub(super) fn finish(mut self, batch: &mut Batch) -> Option<ID3D12CommandList> {
        self.flush(batch);
        let (allocator, list) = self.command.take()?;
        // SAFETY: the command list is open and all operands are retained.
        if let Err(e) = unsafe { list.Close() } {
            fail(format_args!("texture upload prelude did not close ({e})"));
        }
        let native = list
            .cast()
            .unwrap_or_else(|e| fail(format_args!("texture upload prelude cast failed ({e})")));
        self.owner.commands.push((allocator, list));
        Some(native)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_ranges_never_overlap_or_exceed_the_lease() {
        let mut used = 0;
        for bytes in [1, 511, 512, 513, 1025, 2048] {
            let (at, end) = aligned_range(used, bytes, 8192).unwrap();
            assert!(at >= used && at % 512 == 0 && end % 512 == 0 && end >= at + bytes);
            used = end;
        }
        assert_eq!(aligned_range(used, 8192, 8192), None);
        assert_eq!(aligned_range(u64::MAX, 1, u64::MAX), None);
        assert_eq!(aligned_range(0, u64::MAX, u64::MAX), None);
        assert_eq!(aligned_range(0, 0, 8192), None);
    }
    #[test]
    fn snapshot_chunks_respect_remaining_budget() {
        assert_eq!(chunk_size(1, PER_FLIGHT), Some(MIN_CHUNK));
        assert_eq!(chunk_size(513, 1024), Some(1024));
        assert_eq!(chunk_size(513, 1023), None);
        assert_eq!(chunk_size(0, PER_FLIGHT), None);
        assert_eq!(chunk_size(u64::MAX, u64::MAX), None);
    }
}
