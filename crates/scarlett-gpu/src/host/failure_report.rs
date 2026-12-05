//! failure report.
use super::*;

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
pub(super) static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Stable, locale-independent labels for crash triage, not root-cause claims.
fn failure_class(code: u32) -> &'static str {
    match code {
        0x887a0005 => "DEVICE_REMOVED",
        0x887a0006 => "DEVICE_HUNG",
        0x887a0007 => "DEVICE_RESET",
        0x887a0020 => "DRIVER_INTERNAL_ERROR",
        0x8007000e => "OUT_OF_MEMORY",
        0 => "DEVICE_OK",
        _ => "OTHER_HRESULT",
    }
}

#[test]
fn gpu_failure_classification_is_locale_independent() {
    assert_eq!(failure_class(0x887a0006), "DEVICE_HUNG");
    assert_eq!(failure_class(0x887a0007), "DEVICE_RESET");
    assert_eq!(failure_class(0x8007000e), "OUT_OF_MEMORY");
    assert_eq!(failure_class(0), "DEVICE_OK");
    assert_eq!(failure_class(0x80004005), "OTHER_HRESULT");
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`SCARLETT_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = made_host() {
        // SAFETY: a plain query.
        match unsafe { host.device.GetDeviceRemovedReason() } {
            Ok(()) => text.push_str("; GetDeviceRemovedReason=0x00000000 (device not removed)"),
            Err(e) => {
                let code = e.code().0 as u32;
                text.push_str(&format!(
                    "; GetDeviceRemovedReason={code:#010x}; device removed: {e}; failure_class={}",
                    failure_class(code)
                ));
                log_removal_context();
            }
        }
        host.log_video_memory("at fatal GPU error");
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => {
                text.push_str("; a diagnostics build with SCARLETT_D3D12_DEBUG=1 names the command")
            }
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}
