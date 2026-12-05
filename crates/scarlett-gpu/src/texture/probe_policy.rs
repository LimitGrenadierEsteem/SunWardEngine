//! Opt-in alternative to QueryWorkingSetEx; no inferred page residency.
use std::sync::OnceLock;
use std::time::Duration;

pub(super) fn direct_probe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_DIRECT_PROBE").is_some_and(|v| v == "1"))
}

#[inline]
pub(super) fn query(direct: bool, ask: impl FnOnce() -> bool) -> Option<bool> {
    if direct { None } else { Some(ask()) }
}

pub(super) fn report_slow(address: usize, pages: usize, success: bool, elapsed: Duration) {
    if elapsed < Duration::from_millis(20) {
        return;
    }
    tracing::info!(target:"scarlett_gpu::texture_profile",
        frame=crate::frame::current(), address=format_args!("{address:#x}"), pages, success,
        elapsed_us=elapsed.as_micros() as u64, "slow_working_set_query");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bypass_never_calls_kernel_or_claims_residency() {
        assert_eq!(query(true, || panic!("kernel called")), None);
        assert_eq!(query(false, || false), Some(false));
        assert_eq!(query(false, || true), Some(true));
    }
}
