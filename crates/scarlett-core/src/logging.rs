//! One tracing setup for every binary.
//!
//! Filter with `SCARLETT_LOG` (falls back to `RUST_LOG`), e.g.
//! `SCARLETT_LOG=scarlett_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for. `scarlett_gpu::host`
//! logs at info unless the filter names `scarlett_gpu` itself.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The GPU host's lines (frame times, refused pipelines, heap caps, the
/// upscaler) are what a player's log is read for; a filter that does not
/// name `scarlett_gpu` itself (`SCARLETT_LOG=warn`, the launcher's) keeps
/// them at info.
const GPU_HOST: &str = "scarlett_gpu::host=info";

/// The filter text: `asked`, or `default_level`, with [`GPU_HOST`] unless it
/// already says something of `scarlett_gpu`.
pub fn filter_text(asked: Option<&str>, default_level: &str) -> String {
    let base = asked
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .unwrap_or(default_level);
    if base.contains("scarlett_gpu") {
        base.to_owned()
    } else {
        format!("{base},{GPU_HOST}")
    }
}

fn explicit_filter<'a>(cli: Option<&'a str>, config: Option<&'a str>) -> Option<&'a str> {
    cli.or(config)
}
pub fn configured_filter() -> anyhow::Result<Option<String>> {
    let explicit = std::env::var_os("SCARLETT_CONFIG").filter(|p| !p.is_empty());
    let path = explicit
        .clone()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "scarlett.toml".into());
    if !path.is_file() && explicit.is_none() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&path)?;
    #[derive(serde::Deserialize, Default)]
    struct Logging {
        level: Option<String>,
    }
    #[derive(serde::Deserialize)]
    struct File {
        #[serde(default)]
        logging: Logging,
    }
    let parsed: File = toml::from_str(&raw)?;
    Ok(parsed.logging.level)
}
// Startup policy: 0 = legacy/uninitialized, 1 = disabled, 2 = debug,
// 3 = trace. Published before workers and OnceLock-based profile switches.
static PROFILE_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
fn profile_mode(level: LevelFilter, strict: bool) -> u8 {
    if level >= LevelFilter::TRACE {
        3
    } else if level >= LevelFilter::DEBUG {
        2
    } else if strict {
        1
    } else {
        0
    }
}
fn profile_choice(mode: u8, requested: Option<bool>, trace_only: bool) -> bool {
    match mode {
        0 => requested.unwrap_or(false),
        1 => false,
        2 => requested.unwrap_or(!trace_only),
        _ => requested.unwrap_or(true),
    }
}
/// Explicit off/error/warn/info disables optional profiling even when old
/// environment switches request it. In debug/trace, individual opt-outs
/// remain available for controlled experiments. Legacy launches keep flags.
pub fn profile_enabled(key: &str, trace_only: bool) -> bool {
    if !cfg!(feature = "diagnostics") {
        return false;
    }
    let mode = PROFILE_MODE.load(std::sync::atomic::Ordering::Acquire);
    if mode == 1 {
        return false;
    }
    let requested = std::env::var_os(key).map(|v| v == "1");
    profile_choice(mode, requested, trace_only)
}
/// File-based sampling/capture requests require their own explicit path.
pub fn explicit_profile_allowed() -> bool {
    cfg!(feature = "diagnostics") && PROFILE_MODE.load(std::sync::atomic::Ordering::Acquire) != 1
}
pub fn slow_profile_threshold_ms() -> u64 {
    if !cfg!(feature = "diagnostics") {
        return 0;
    }
    let mode = PROFILE_MODE.load(std::sync::atomic::Ordering::Acquire);
    if mode == 1 {
        return 0;
    }
    std::env::var("SCARLETT_SLOW_PROFILE_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(match mode {
            2 => 10,
            3 => 1,
            _ => 0,
        })
        .min(60000)
}
fn publish_profile_mode(filter: &EnvFilter, strict: bool) {
    let level = filter.max_level_hint().unwrap_or(LevelFilter::OFF).min(CAP);
    PROFILE_MODE.store(
        profile_mode(level, strict),
        std::sync::atomic::Ordering::Release,
    );
}
pub fn init_configured(default_level: &str, cli: Option<&str>) -> anyhow::Result<()> {
    let config = if cli.is_none() {
        configured_filter()?
    } else {
        None
    };
    if let Some(value) = explicit_filter(cli, config.as_deref()) {
        anyhow::ensure!(!value.trim().is_empty(), "logging filter must not be empty");
        let filter = EnvFilter::try_new(value)?;
        publish_profile_mode(&filter, true);
        install(filter);
    } else {
        init(default_level);
    }
    Ok(())
}
pub fn init(default_level: &str) {
    let asked = std::env::var("SCARLETT_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok();
    let filter = EnvFilter::try_new(filter_text(asked.as_deref(), default_level))
        .or_else(|_| EnvFilter::try_new(filter_text(None, default_level)))
        .unwrap_or_else(|_| EnvFilter::new(default_level));
    publish_profile_mode(&filter, false);
    install(filter);
}

mod async_writer;

/// Flush pending asynchronous events on normal CLI return.
pub struct FlushGuard;
impl Drop for FlushGuard {
    fn drop(&mut self) {
        async_writer::flush();
    }
}

fn install(filter: EnvFilter) {
    let base = tracing_subscriber::registry().with(CAP).with(filter);
    if cfg!(feature = "diagnostics")
        && std::env::var_os("SCARLETT_ASYNC_LOG").is_some_and(|v| v == "1")
        && async_writer::start()
    {
        let _ = base
            .with(
                tracing_subscriber::fmt::layer()
                    .with_target(true)
                    .with_writer(async_writer::EventWriter::new),
            )
            .try_init();
    } else {
        let _ = base
            .with(
                tracing_subscriber::fmt::layer()
                    .with_target(true)
                    .with_writer(std::io::stderr),
            )
            .try_init();
    }
}

#[cfg(test)]
mod tests {
    use super::filter_text;

    #[test]
    fn profiling_levels_and_legacy_overrides() {
        use super::{LevelFilter, profile_choice as choice, profile_mode as mode};
        for level in [
            LevelFilter::OFF,
            LevelFilter::ERROR,
            LevelFilter::WARN,
            LevelFilter::INFO,
        ] {
            assert!(!choice(mode(level, true), Some(true), false));
            assert!(choice(mode(level, false), Some(true), false));
        }
        let debug = mode(LevelFilter::DEBUG, true);
        assert!(choice(debug, None, false));
        assert!(!choice(debug, None, true));
        assert!(choice(debug, Some(true), true));
        assert!(!choice(debug, Some(false), false));
        let trace = mode(LevelFilter::TRACE, true);
        assert!(choice(trace, None, true));
        assert!(!choice(trace, Some(false), true));
    }
    #[test]
    fn cli_overrides_config() {
        assert_eq!(
            super::explicit_filter(Some("debug"), Some("error")),
            Some("debug")
        );
        assert_eq!(super::explicit_filter(None, Some("off")), Some("off"));
        assert_eq!(super::explicit_filter(None, None), None);
    }
    #[test]
    fn gpu_host_logs_info() {
        assert_eq!(filter_text(None, "info"), "info,scarlett_gpu::host=info");
        assert_eq!(
            filter_text(Some("warn"), "info"),
            "warn,scarlett_gpu::host=info"
        );
        assert_eq!(
            filter_text(Some("warn,scarlett_gpu=error"), "info"),
            "warn,scarlett_gpu=error"
        );
        assert_eq!(
            filter_text(Some(" "), "info"),
            "info,scarlett_gpu::host=info"
        );
    }
}
