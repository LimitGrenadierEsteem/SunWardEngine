//! resource access for Shadow.
use super::*;

/// A validated range in the exact retained native buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeSpan {
    pub(crate) gpu: u64,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

impl Shadow {
    pub(crate) fn native_span(&self, address: u64, len: u64) -> Option<NativeSpan> {
        // Some isolated CPU-only fixtures have no D3D12 backing.
        if self.gpu == 0 || len == 0 {
            return None;
        }
        let bias = self.place.as_ref().map_or(0, |p| p.1);
        let gpu = checked_native_range(
            self.start,
            self.len,
            self.gpu,
            bias,
            self.width(),
            address,
            len,
        )?;
        let base = *self
            .native_base
            .get_or_init(|| unsafe { self.buffer.GetGPUVirtualAddress() });
        let offset = native_offset(base, gpu, bias, address.checked_sub(self.start)?)?;
        Some(NativeSpan { gpu, offset, len })
    }
    pub(crate) fn checked_gpu_range(&self, address: u64, len: u64) -> Option<u64> {
        Some(self.native_span(address, len)?.gpu)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    pub(super) fn placed(
        placed: crate::inplace::Placed,
        start: u64,
        len: u64,
        window: bool,
    ) -> Shadow {
        crate::host::name(&placed.buffer, || {
            format!("title memory {start:#x}+{len:#x} in place")
        });
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self
            .width
            .get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    pub(super) fn new(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
    ) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            native_base: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            mapped: false,
            place: None,
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    pub(super) fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (
            from - start,
            address.saturating_add(len).clamp(from, end) - start,
        )
    }
}

fn native_offset(base: u64, gpu: u64, bias: u64, delta: u64) -> Option<u64> {
    if base == 0 {
        return None;
    }
    let offset = bias.checked_add(delta)?;
    (base.checked_add(offset)? == gpu).then_some(offset)
}

fn checked_native_range(
    start: u64,
    span: u64,
    gpu: u64,
    bias: u64,
    width: u64,
    address: u64,
    len: u64,
) -> Option<u64> {
    if len == 0 || gpu == 0 {
        return None;
    }
    start.checked_add(span)?;
    let delta = address.checked_sub(start)?;
    let end = delta.checked_add(len)?;
    if end > span || bias.checked_add(end)? > width {
        return None;
    }
    let translated = gpu.checked_add(delta)?;
    translated.checked_add(len)?;
    Some(translated)
}

#[cfg(test)]
mod native_gpu_range_tests {
    use super::*;
    #[test]
    fn native_offset_requires_the_actual_backing() {
        assert_eq!(native_offset(0x8000, 0x8050, 0x40, 0x10), Some(0x50));
        assert_eq!(native_offset(0x8000, 0x8010, 0x40, 0x10), None);
        assert_eq!(native_offset(0, 0x40, 0x40, 0), None);
        assert_eq!(native_offset(u64::MAX, 0, 1, 0), None);
    }
    #[test]
    fn native_gpu_range_checks_guest_and_host_bounds() {
        let r = |a, n| checked_native_range(0x1000, 0x100, 0x8000, 0x40, 0x120, a, n);
        assert_eq!(r(0x1010, 0x20), Some(0x8010));
        assert_eq!(r(0x10df, 1), Some(0x80df));
        assert_eq!(r(0x10df, 2), None);
        assert_eq!(r(0xfff, 1), None);
        assert_eq!(r(0x1100, 1), None);
        assert_eq!(r(0x1000, 0), None);
        assert_eq!(r(0x1000, u64::MAX), None);
        assert_eq!(checked_native_range(1, 16, u64::MAX - 4, 0, 16, 1, 8), None);
    }
}
