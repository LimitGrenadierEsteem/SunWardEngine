//! Geometry for a bounded raw descriptor over an existing native resource.
//!
//! The physical D3D12 raw view starts at a 16-byte aligned offset and
//! contains whole dwords. The shader must apply the bias and check the
//! original logical byte length, not the physical descriptor length.
//! No resource allocation or copy is needed to represent this geometry.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RawViewWindow {
    pub first_dword: u64,
    pub dwords: u32,
    pub byte_bias: u32,
    pub logical_bytes: u64,
}
impl RawViewWindow {
    pub(crate) fn plan(offset: u64, len: u64, width: u64) -> Option<Self> {
        if len == 0 { return None; }
        let logical_end = offset.checked_add(len)?;
        if logical_end > width { return None; }
        let start = offset & !15;
        let end = logical_end.checked_next_multiple_of(4)?;
        // Never clamp the end: that would silently truncate a valid byte
        // access. The allocation must contain the complete physical view.
        if end > width { return None; }
        Some(Self {
            first_dword: start / 4,
            dwords: u32::try_from((end - start) / 4).ok()?,
            byte_bias: (offset - start) as u32,
            logical_bytes: len,
        })
    }

    /// Reference contract for shader lowering. Bounds check the original
    /// logical range before adding the bias; reject arithmetic overflow and
    /// illegal physical alignment (e.g. atomics). Byte/halfword lowering
    /// must handle sub-dword accesses explicitly, not widen the logical view.
    pub(super) fn checked_byte_offset(
        self, logical_offset: u64, bytes: u64, alignment: u64,
    ) -> Option<u32> {
        if bytes == 0 || !alignment.is_power_of_two()
            || logical_offset.checked_add(bytes)? > self.logical_bytes
        {
            return None;
        }
        let physical = u64::from(self.byte_bias).checked_add(logical_offset)?;
        if physical % alignment != 0
            || physical.checked_add(bytes)? > u64::from(self.dwords) * 4
        {
            return None;
        }
        // DXIL raw buffer coordinates are u32; never silently wrap.
        u32::try_from(physical.checked_add(bytes - 1)?).ok()?;
        u32::try_from(physical).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn misaligned_view_is_a_window_on_the_same_resource() {
        let w = RawViewWindow::plan(0x108, 48, 4096).unwrap();
        assert_eq!((w.first_dword, w.dwords, w.byte_bias, w.logical_bytes), (0x40,14,8,48));
        assert_eq!(w.checked_byte_offset(0,4,4), Some(8));
        assert_eq!(w.checked_byte_offset(44,4,4), Some(52));
        assert_eq!(w.checked_byte_offset(48,4,4), None);
        assert_eq!(w.checked_byte_offset(46,4,1), None);
    }
    #[test]
    fn prefix_and_tail_padding_do_not_extend_logical_access() {
        let w = RawViewWindow::plan(19, 5, 64).unwrap();
        assert_eq!((w.first_dword,w.dwords,w.byte_bias), (4,2,3));
        assert_eq!(w.checked_byte_offset(0,1,1), Some(3));
        assert_eq!(w.checked_byte_offset(1,4,4), Some(4));
        assert_eq!(w.checked_byte_offset(0,4,4), None);
        assert_eq!(w.checked_byte_offset(4,2,1), None);
        assert_eq!(w.checked_byte_offset(5,1,1), None);
        let tail = RawViewWindow::plan(16, 5, 64).unwrap();
        assert_eq!(tail.dwords, 2);
        assert_eq!(tail.checked_byte_offset(4,1,1), Some(4));
        assert_eq!(tail.checked_byte_offset(4,4,4), None);
    }
    #[test]
    fn bounds_and_overflow_are_not_silently_truncated() {
        assert!(RawViewWindow::plan(0,0,64).is_none());
        assert!(RawViewWindow::plan(15,2,17).is_none()); // lacks physical tail
        assert!(RawViewWindow::plan(60,8,64).is_none());
        assert!(RawViewWindow::plan(u64::MAX-3,8,u64::MAX).is_none());
        assert!(RawViewWindow::plan(0,(u64::from(u32::MAX)+1)*4,u64::MAX).is_none());
        let w = RawViewWindow::plan(0,1<<33,1<<33).unwrap();
        assert_eq!(w.checked_byte_offset(u64::from(u32::MAX), 2, 1),None);
        assert_eq!(w.checked_byte_offset(u64::MAX, 2, 1),None);
        assert_eq!(w.checked_byte_offset(0, 0, 1),None);
    }
    #[test]
    fn every_bias_preserves_the_original_span() {
        for bias in 0..16 {
            for len in 1..129 {
                let w = RawViewWindow::plan(256+bias,len,1024).unwrap();
                assert_eq!(w.first_dword*4+u64::from(w.byte_bias),256+bias);
                assert_eq!(w.checked_byte_offset(len-1,1,1),Some((bias+len-1) as u32));
                assert_eq!(w.checked_byte_offset(len,1,1),None);
            }
        }
    }
}
