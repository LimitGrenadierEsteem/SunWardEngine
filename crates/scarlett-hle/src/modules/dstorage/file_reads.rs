use super::*;

/// Another handle to `file`, for reading; `None` if the host gives none
/// (then the first one is used).
pub(super) fn reopen(file: &std::fs::File, flags: u32) -> Option<std::fs::File> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
    // SAFETY: a file we hold open.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, flags) };
    if handle == INVALID_HANDLE_VALUE {
        tracing::warn!(error = %std::io::Error::last_os_error(), flags, "dstorage: a file could not be opened again");
        return None;
    }
    // SAFETY: a handle just opened, ours alone.
    Some(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// A read through a handle opened for overlapped reads, waited for.
pub(super) fn read_overlapped(
    file: &std::fs::File,
    out: &mut [u8],
    offset: u64,
) -> std::io::Result<usize> {
    scarlett_core::profile_scope!("read_overlapped", out.len());
    if out.is_empty() {
        return Ok(0);
    }
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;
    /// Set when this thread's read is done.
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: our own event.
            unsafe { CloseHandle(self.0) };
        }
    }
    thread_local! {
        static DONE: Event =
            // SAFETY: a plain manual-reset event.
            Event(unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) });
    }
    DONE.with(|done| {
        if done.0.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut overlapped = OVERLAPPED {
            hEvent: done.0,
            ..Default::default()
        };
        overlapped.Anonymous.Anonymous.Offset = offset as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let len = out.len().min(1 << 30) as u32;
        let mut n = 0;
        // SAFETY: `out` and `overlapped` stay until the read is done, which
        // is waited for.
        let mut read = unsafe {
            ReadFile(
                file.as_raw_handle(),
                out.as_mut_ptr(),
                len,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        } != 0;
        let mut error = std::io::Error::last_os_error();
        if read || error.raw_os_error() == Some(ERROR_IO_PENDING as i32) {
            // SAFETY: as above.
            read =
                unsafe { GetOverlappedResult(file.as_raw_handle(), &overlapped, &mut n, 1) } != 0;
            error = std::io::Error::last_os_error();
        }
        match error.raw_os_error() {
            _ if read => Ok(n as usize),
            Some(code) if code == ERROR_HANDLE_EOF as i32 => Ok(0),
            _ => Err(error),
        }
    })
}

/// A read past the file cache: of the whole sectors around the bytes, into
/// a buffer of this thread's, unless `out` takes them as they are.
pub(super) fn read_direct(
    file: &std::fs::File,
    out: &mut [u8],
    offset: u64,
) -> std::io::Result<usize> {
    scarlett_core::profile_scope!("read_direct", out.len());
    use super::pc_file_policy::{DIRECT_SECTOR, direct_read_plan};
    if out.is_empty() {
        return Ok(0);
    }
    if offset % DIRECT_SECTOR as u64 == 0
        && out.len() % DIRECT_SECTOR == 0
        && out.as_ptr() as usize % DIRECT_SECTOR == 0
    {
        return read_overlapped(file, out, offset);
    }
    let plan = direct_read_plan(offset, out.len())
        .ok_or_else(|| std::io::Error::from_raw_os_error(87))?;
    thread_local! {
        static BUFFER: std::cell::RefCell<Vec<u8>> = const {
            std::cell::RefCell::new(Vec::new())
        };
    }
    BUFFER.with_borrow_mut(|buffer| {
        // Grow only to the actual high-water mark, including alignment
        // padding. Small requests no longer allocate a full MiB per worker.
        let required = plan.scratch_bytes();
        if buffer.len() < required {
            let additional = required - buffer.len();
            buffer.try_reserve_exact(additional)
                .map_err(|_| std::io::Error::from_raw_os_error(8))?;
            buffer.resize(required, 0);
        }
        let skip = buffer.as_ptr().align_offset(DIRECT_SECTOR);
        let aligned = &mut buffer[skip..skip + plan.bytes];
        let read = read_overlapped(file, aligned, plan.offset)?;
        let n = read.saturating_sub(plan.prefix).min(out.len());
        out[..n].copy_from_slice(&aligned[plan.prefix..plan.prefix + n]);
        Ok(n)
    })
}
