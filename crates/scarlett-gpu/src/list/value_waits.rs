//! value waits.
use super::*;

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    pub(super) address: u64,
    pub(super) comparison: u32,
    pub(super) reference: u64,
    pub(super) wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `SCARLETT_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    pub(super) fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("SCARLETT_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    #[cfg(windows)]
    pub(crate) fn report_blocked(&self, ready: bool) {
        use std::{collections::VecDeque, sync::{Mutex, OnceLock}, time::{Duration, Instant}};
        type Key = (u64, u32, u64, bool);
        type Entry = (Key, Instant, Instant);
        static BLOCKED: OnceLock<Mutex<VecDeque<Entry>>> = OnceLock::new();
        // Keep only a bounded set of active predicates. Clear on success,
        // so a later reuse of the address starts a fresh timeout.
        let key = (self.address, self.comparison, self.reference, self.wide);
        if ready && BLOCKED.get().is_none() {
            return;
        }
        let now = Instant::now();
        let mut entries = BLOCKED.get_or_init(|| Mutex::new(VecDeque::new()))
            .lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = entries.iter().position(|e| e.0 == key) {
            if ready {
                entries.remove(i);
                return;
            }
            let entry = &mut entries[i];
            if now.duration_since(entry.1) >= Duration::from_secs(2)
                && now.duration_since(entry.2) >= Duration::from_secs(2)
            {
                let elapsed = now.duration_since(entry.1).as_millis() as u64;
                entry.2 = now;
                drop(entries);
                let mut raw = [0u8; 8];
                let bytes = if self.wide { 8 } else { 4 };
                let observed = crate::host::read_into(self.address as *const u8, &mut raw[..bytes])
                    .then(|| u64::from_le_bytes(raw));
                tracing::warn!(address = format_args!("{:#x}", self.address),
                    comparison = self.comparison, reference = self.reference, observed = ?observed,
                    wide = self.wide, elapsed_ms = elapsed, "GPU location wait remains blocked");
                #[cfg(feature = "diagnostics")]
                crate::list::value_trace::report(self.address as usize,bytes,self.reference);
            }
        } else if !ready {
            if entries.len() == 64 {
                entries.pop_front();
            }
            entries.push_back((key, now, now));
        }
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
pub(super) static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> =
    std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let index = super::submission_index::SubmissionIndex::new(lists);
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if index.first(list as This).is_none() {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let index = super::submission_index::SubmissionIndex::new(lists);
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| match index.first(list as This) {
        Some(i) => {
            by[i].push(wait);
            false
        }
        None => true,
    });
    by
}

pub(super) fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
pub(super) extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
) {
    wait_for(this, address, comparison, reference, false);
}
pub(super) extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
) {
    wait_for(this, address, comparison, reference, true);
}
