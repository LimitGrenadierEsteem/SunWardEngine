//! Win32 file-range and retry policy, independent of the title ABI.

/// Windows byte offsets use signed 64-bit LARGE_INTEGER values. Refuse an
/// overflowing or out-of-range interval before allocating or touching I/O.
pub(super) fn valid_range(offset: u64, len: usize) -> bool {
    u64::try_from(len).ok()
        .and_then(|len| offset.checked_add(len))
        .is_some_and(|end| end <= i64::MAX as u64)
}

/// The existing conservative alignment and maximum chunk for unbuffered I/O.
pub(super) const DIRECT_SECTOR: usize = 4096;
pub(super) const DIRECT_MAX_READ: usize = 1 << 20;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct DirectReadPlan {
    pub offset: u64,
    pub prefix: usize,
    pub bytes: usize,
}

impl DirectReadPlan {
    pub fn scratch_bytes(&self) -> usize {
        self.bytes + DIRECT_SECTOR - 1
    }
}

/// Plan only the next aligned chunk. Cap before rounding so even a very
/// large caller buffer cannot overflow the alignment arithmetic.
pub(super) fn direct_read_plan(offset: u64, len: usize) -> Option<DirectReadPlan> {
    if len == 0 || !valid_range(offset, len) {
        return None;
    }
    let prefix = (offset % DIRECT_SECTOR as u64) as usize;
    let payload = len.min(DIRECT_MAX_READ - prefix);
    let bytes = (prefix + payload).next_multiple_of(DIRECT_SECTOR);
    let offset = offset - prefix as u64;
    if !valid_range(offset, bytes) {
        return None;
    }
    Some(DirectReadPlan { offset, prefix, bytes })
}

/// Only retry errors that may clear without changing the request. Access
/// and buffer errors include a GPU-visible mapping temporarily guarded by
/// the host. Permanent errors (bad path, handle, parameters, CRC, EOF)
/// must be surfaced immediately instead of consuming the worker's budget.
pub(super) fn retryable(error: &std::io::Error) -> bool {
    matches!(error.raw_os_error(),
        Some(5       // ERROR_ACCESS_DENIED: guarded mapped destination
            | 8      // ERROR_NOT_ENOUGH_MEMORY
            | 21     // ERROR_NOT_READY
            | 32     // ERROR_SHARING_VIOLATION
            | 33     // ERROR_LOCK_VIOLATION
            | 170    // ERROR_BUSY
            | 299    // ERROR_PARTIAL_COPY
            | 998    // ERROR_NOACCESS
            | 1237   // ERROR_RETRY
            | 1450   // ERROR_NO_SYSTEM_RESOURCES
            | 1453   // ERROR_WORKING_SET_QUOTA
            | 1784   // ERROR_INVALID_USER_BUFFER
            | 1816)) // ERROR_NOT_ENOUGH_QUOTA
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_file_range_rejects_overflow_and_signed_limit() {
        assert!(valid_range(0, 0));
        assert!(valid_range(0x1_0000_0000, 65536));
        assert!(valid_range(i64::MAX as u64 - 1, 1));
        assert!(!valid_range(i64::MAX as u64, 1));
        assert!(!valid_range(u64::MAX, 1));
        assert!(!valid_range(u64::MAX, 0));
    }
    #[test]
    fn small_direct_read_needs_only_one_sector_and_alignment_padding() {
        let p = direct_read_plan(17, 100).unwrap();
        assert_eq!(p, DirectReadPlan { offset: 0, prefix: 17, bytes: 4096 });
        assert_eq!(p.scratch_bytes(), 8191);
        let p = direct_read_plan(4095, 2).unwrap();
        assert_eq!(p.bytes, 8192);
        assert_eq!(p.prefix, 4095);
        assert_eq!(p.offset, 0);
    }
    #[test]
    fn direct_read_chunks_are_bounded_and_aligned() {
        for prefix in [0, 1, 4095] {
            let p = direct_read_plan(0x1_0000_0000 + prefix, 16 * DIRECT_MAX_READ).unwrap();
            assert_eq!(p.offset, 0x1_0000_0000);
            assert_eq!(p.prefix, prefix as usize);
            assert_eq!(p.bytes, DIRECT_MAX_READ);
            assert_eq!(p.bytes % DIRECT_SECTOR, 0);
            assert!(p.scratch_bytes() <= DIRECT_MAX_READ + DIRECT_SECTOR - 1);
        }
        assert!(direct_read_plan(17, 0).is_none());
        assert!(direct_read_plan(u64::MAX, 1).is_none());
        assert!(direct_read_plan(i64::MAX as u64 - 1, 1).is_none());
    }
    #[test]
    fn transient_host_errors_keep_bounded_retry() {
        for code in [5, 8, 21, 32, 33, 170, 299, 998, 1237, 1450, 1453, 1784, 1816] {
            assert!(retryable(&std::io::Error::from_raw_os_error(code)), "{code}");
        }
    }
    #[test]
    fn permanent_errors_fail_without_backoff() {
        for code in [2, 3, 6, 13, 23, 38, 87, 112, 1117] {
            assert!(!retryable(&std::io::Error::from_raw_os_error(code)), "{code}");
        }
        assert!(!retryable(&std::io::Error::other("unknown")));
    }
}
