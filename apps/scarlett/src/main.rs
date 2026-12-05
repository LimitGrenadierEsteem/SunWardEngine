//! `scarlett`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

// Agility SDK exports are initialized once, before any D3D12 use.
#[used]
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut D3D12SDKVersion: u32 = 0;

#[used]
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut D3D12SDKPath: *const u8 = c".\\".as_ptr().cast();
mod agility;
mod capabilities;
mod census;
mod inspect;
#[cfg(windows)]
mod pipeline_cache;
#[cfg(all(windows, feature = "diagnostics"))]
mod replay;
mod run;
#[cfg(windows)]
mod script_hook;
mod shader;
mod translate;
#[cfg(windows)]
mod warm;

use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "SunWardEngine",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Override [logging].level (off/error/warn/info/debug/trace or target filter).
    #[arg(long, global = true, value_name = "FILTER")]
    log_level: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`SCARLETT_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
        /// Warm the run's shader cache: a file of shader hashes (the 16
        /// hex digits a run's log names a shader by, anywhere in a line);
        /// the containers with those hashes are translated into the
        /// cache and nothing else is done. Set `SCARLETT_HOST_WAVE` and
        /// `SCARLETT_VIEW_LIMIT` to what the run's log says of the host.
        #[arg(long)]
        warm: Option<PathBuf>,
    },
    /// Translate every shader found (as `translate` finds them) into the
    /// shader cache, so that no run has to: a few minutes, once per change
    /// of the translator.
    Shaders {
        paths: Vec<PathBuf>,
        /// Worker threads (default: every logical core).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
    },
    /// Make the host pipelines of every pipeline the title ever created
    /// (runs with `SCARLETT_PIPELINE_BOOK=1` write them down), so that the
    /// driver's cache on disk has them before a run needs one: once per change
    /// of the translator or the driver. Goes on where it was stopped.
    ///
    /// Pipelines that crash or hang the compiler are listed in `warm-bad.txt`
    /// with the current fingerprint and retried automatically after a driver
    /// or translator change. Every run first makes each listed pipeline again,
    /// alone in a process of its own, and takes those it makes off the list
    /// (`SCARLETT_WARM_RETRY=0`: not). Runs never read the list: a pipeline
    /// the title draws with is always made. Set `SCARLETT_WARM_BAD=0` to ignore `warm-bad.txt`
    /// for this invocation.
    #[cfg(windows)]
    Warm {
        /// Processes at once (default: two thirds of the logical cores).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
        /// At most this many pipelines.
        #[arg(long)]
        limit: Option<usize>,
        /// Retry pipelines already made or listed in `warm-bad.txt` too.
        #[arg(long)]
        again: bool,
        /// Only the pipelines earlier runs drew with.
        #[arg(long)]
        used: bool,
        /// (What the processes it starts are given.)
        #[arg(long, hide = true)]
        these: Option<String>,
    },
    /// Build everything ahead of a run, no game window, on every core: all
    /// shader translations, then the host pipelines earlier runs drew with
    /// into the pipeline library (with --all, every other known pipeline for
    /// the driver's cache too). Progress: `prepare step|progress|done` lines.
    #[cfg(windows)]
    Prepare {
        /// Threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Also every other pipeline the title ever created (long).
        #[arg(long)]
        all: bool,
    },
    /// Precompile a bounded batch of recorded title PSOs with the same
    /// Agility SDK and native PC profile as a real launch. No game window.
    #[cfg(windows)]
    PrepareNativePsos {
        /// Same VERSION=absolute SDK directory as the game launch.
        #[arg(long)]
        d3d12_sdk:String,
        /// Native D3D12 compilation threads.
        #[arg(long, value_parser=parse_jobs)]
        jobs:Option<usize>,
        /// Number of distinct pipelines in this bounded batch (1..=512).
        #[arg(long,default_value_t=128)]
        limit:usize,
        /// Offset into the ordered, distinct inventory.
        #[arg(long,default_value_t=0)]
        offset:usize,
        /// Also include pipelines not yet used by earlier runs.
        #[arg(long)]
        all:bool,
    },
    /// Decode the title's precompiled pipeline cache (in `shaders.rpf`)
    /// offline and write each record's key as the runtime names the
    /// pipeline (state text, shader hashes, title pipeline key) to a file
    /// outside the repository; with --book, set a recorded book beside it;
    /// with --seed or --fill, have them made before a run.
    #[cfg(windows)]
    PipelineCache {
        /// The game folder (or its `shaders.rpf`).
        game: PathBuf,
        /// Where the keys go (default: the cache's `pipelines` folder).
        #[arg(long)]
        out: Option<PathBuf>,
        /// A `known-pipelines.bin` (or its folder) to compare with.
        #[arg(long)]
        book: Option<PathBuf>,
        /// Write the records decoded whole into the book of the cache's
        /// `pipelines` folder (as runs with `SCARLETT_PIPELINE_BOOK=1` write
        /// the pipelines the title creates), for `scarlett warm` to make.
        #[arg(long)]
        seed: bool,
        /// Seed, then make their host pipelines into the pipeline library
        /// runs load from (needs the shader cache: `scarlett shaders` first).
        #[arg(long)]
        fill: bool,
        /// Threads for --fill (default: every logical core).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
    },
    /// Print the shader translator's fingerprint (`translator <hex>`): the
    /// shader cache is valid for one fingerprint, so a launcher re-prepares
    /// only when it changes.
    Fingerprint,
    /// Report this build's declared configuration capabilities as JSON (schema 1).
    Capabilities {
        #[arg(long)]
        json: bool,
    },
    /// Query the actual PC device and memory adapters without running a title.
    #[cfg(windows)]
    PcHardwareProbe {
        #[arg(long)]
        d3d12_sdk: Option<String>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// Map and bind the actual title, then run a native GPU smoke scene
        /// instead of calling its entry point. Requires a diagnostics build.
        /// No title archives are synthesized or loaded by the scene.
        #[arg(long, num_args=0..=1, default_missing_value="120",
            value_parser=clap::value_parser!(u32).range(1..=600), conflicts_with="execute")]
        smoke_test: Option<u32>,
        /// Legacy title compatibility only. Native PC ABI images ignore this option.
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// PC frame cap: 0 (unlimited), 1..=1000 FPS, or guest (original cadence).
        #[arg(long, value_name = "FPS|guest", value_parser = parse_fps_cap)]
        fps_cap: Option<String>,
        /// Select a native backend by name and absolute DLL path (repeatable).
        #[arg(long = "native-library", value_name = "BACKEND=DLL")]
        native_libraries: Vec<String>,
        /// Optional native DLL directly inside the game's extra directory (repeatable).
        #[arg(long = "extra-library", value_name = "DLL")]
        extra_libraries: Vec<PathBuf>,
        /// Agility SDK selection, VERSION=absolute path to the SDK directory.
        #[arg(long = "d3d12-sdk", value_name = "VERSION=DIR")]
        d3d12_sdk: Option<String>,
        /// Require the named original Xbox DLL to be absent and served by HLE.
        #[arg(long = "retired-xbox", value_name = "DLL")]
        retired_xbox: Vec<String>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Run a captured frame's GPU work again (diagnostics builds; see
    /// docs/replay.md).
    #[cfg(all(windows, feature = "diagnostics"))]
    Replay(replay::Replay),
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn parse_fps_cap(value: &str) -> Result<String, &'static str> {
    if value == "guest" {
        return Ok(value.into());
    }
    match value.parse::<u32>() {
        Ok(n @ 0..=1000) => Ok(n.to_string()),
        _ => Err("expected 0 (unlimited), 1..=1000 FPS, or guest"),
    }
}

fn parse_jobs(value: &str) -> Result<usize, &'static str> {
    value
        .parse::<NonZeroUsize>()
        .map(NonZeroUsize::get)
        .map_err(|_| "expected a worker count of 1 or more")
}

fn main() -> Result<()> {
    let _log_flush = scarlett_core::logging::FlushGuard;
    scarlett_core::env::alias_scarlett();
    // Audio helper is not a normal CLI invocation; keep its legacy startup.
    // The audio recorder `run` starts for `SCARLETT_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if scarlett_hle::modules::audio::capture::child(|| scarlett_core::logging::init("info")) {
        return Ok(());
    }
    let cli = Cli::parse();
    // Discovery does not initialize game configuration or logging.
    if matches!(&cli.command, Command::Capabilities { .. }) {
        println!("{}", capabilities::json());
        return Ok(());
    }
    scarlett_core::logging::init_configured("info", cli.log_level.as_deref())?;
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            warm,
        } => {
            // `SCARLETT_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("SCARLETT_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                scarlett_shader::emit::set_view_heap_limit(n);
            }
            // `SCARLETT_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes
            if let Some(n) = std::env::var("SCARLETT_HOST_WAVE")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                scarlett_shader::emit::set_host_max_wave(n);
            }
            if let Some(file) = warm {
                return translate::warm(paths, &file, jobs);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Shaders { paths, jobs } => translate::precompile(paths, jobs),
        #[cfg(windows)]
        Command::Warm {
            jobs,
            limit,
            again,
            used,
            these,
        } => warm::run(jobs, limit, again, used, these),
        #[cfg(windows)]
        Command::Prepare { jobs, all } => warm::prepare(jobs, all),
        #[cfg(windows)]
        Command::PrepareNativePsos {d3d12_sdk,jobs,limit,offset,all} => {
            agility::configure(&d3d12_sdk)?;
            warm::prepare_native(jobs,limit,offset,all)
        },
        #[cfg(windows)]
        Command::PipelineCache {
            game,
            out,
            book,
            seed,
            fill,
            jobs,
        } => pipeline_cache::run(
            game,
            pipeline_cache::Options {
                out,
                book,
                seed,
                fill,
                jobs,
            },
        ),
        Command::Capabilities { .. } => unreachable!("handled before logging"),
        Command::Fingerprint => {
            println!("translator {}", scarlett_hle::SHADER_TRANSLATOR);
            Ok(())
        }
        #[cfg(windows)]
        Command::PcHardwareProbe { d3d12_sdk } => {
            if let Some(selection) = d3d12_sdk.as_deref() { agility::configure(selection)?; }
            scarlett_hle::modules::d3d12x::pc_hardware_probe().map_err(anyhow::Error::msg)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            smoke_test,
            console,
            native_libraries,
            extra_libraries,
            fps_cap,
            d3d12_sdk,
            retired_xbox,
            title_args,
        } => {
            #[cfg(not(all(windows, feature = "diagnostics")))]
            anyhow::ensure!(
                smoke_test.is_none(),
                "--smoke-test requires Windows and a diagnostics build"
            );
            if let Some(cap) = fps_cap.as_deref() {
                // Before the title or GPU workers are started.
                #[cfg(windows)]
                unsafe {
                    std::env::set_var("SCARLETT_FPS_CAP", cap);
                }
                #[cfg(not(windows))]
                let _ = cap;
            }
            if let Some(selection) = d3d12_sdk.as_deref() {
                agility::configure(selection)?;
            }
            extra_libraries::configure(&exe, &extra_libraries);
            configure_native_libraries(&native_libraries)?;
            run::configure_retired(&exe, &retired_xbox)?;
            scarlett_hle::runtime::set_title_program(exe.canonicalize()?.display().to_string());
            scarlett_hle::runtime::set_title_args(title_args);
            run::run(&exe, unimplemented, strict, execute, console, smoke_test)
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        Command::Replay(options) => replay::run(options),
        Command::Config => show_config(),
    }
}

mod extra_libraries;
mod native_abi;

fn native_backend_filename_matches(_id: &str, name: &str, expected: &str) -> bool {
    name.eq_ignore_ascii_case(expected)
}

#[cfg(test)]
#[test]
fn script_hook_vi_requires_canonical_filename() {
    assert!(native_backend_filename_matches(
        "script-hook",
        "ScriptHookVI.dll",
        "ScriptHookVI.dll"
    ));
    assert!(!native_backend_filename_matches(
        "script-hook",
        "SunwardScriptHook.dll",
        "ScriptHookVI.dll"
    ));
    assert!(!native_backend_filename_matches(
        "script-hook",
        "other.dll",
        "ScriptHookVI.dll"
    ));
}

/// Validate the complete selection before changing any process switches.
fn configure_native_libraries(entries: &[String]) -> Result<()> {
    let mut selected = std::collections::BTreeMap::new();
    for entry in entries {
        let (id, raw) = entry
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("native-library expects BACKEND=DLL"))?;
        let (enable, path_key, expected) = match id {
            "gpu-memory" => (
                "SCARLETT_NATIVE_GPU_MEMORY",
                "SCARLETT_NATIVE_GPU_MEMORY_DLL",
                "NativeGpuMemory.dll",
            ),
            "storage" => (
                "SCARLETT_NATIVE_STORAGE",
                "SCARLETT_NATIVE_STORAGE_DLL",
                "NativeStorage.dll",
            ),

            _ => anyhow::bail!("unsupported native backend: {id}"),
        };
        let path = std::path::Path::new(raw);
        anyhow::ensure!(
            path.is_absolute() && path.is_file(),
            "native backend {id}: absolute DLL file required: {raw}"
        );
        anyhow::ensure!(
            path.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| native_backend_filename_matches(id, n, expected)),
            "native backend {id} requires {expected}"
        );
        anyhow::ensure!(!selected.contains_key(id), "duplicate native backend: {id}");
        let path = path.canonicalize()?;
        native_abi::verify_bridge(id, &path)?;
        selected.insert(id, (enable, path_key, path));
    }
    for (id, (enable, path_key, path)) in selected {
        // Windows supports changing the process environment; done before starting the title.
        #[cfg(windows)]
        unsafe {
            std::env::set_var(enable, "1");
            std::env::set_var(path_key, &path);
        }
        #[cfg(not(windows))]
        {
            let _ = (enable, path_key);
            anyhow::bail!("native libraries require Windows");
        }
        #[cfg(windows)]
        {
            let ready = match id {
                "gpu-memory" => scarlett_hle::native_memory_preflight(),
                "storage" => scarlett_hle::modules::native_storage_preflight(),

                _ => false,
            };
            anyhow::ensure!(
                ready,
                "explicit native backend {id} could not load its required exports"
            );
            eprintln!(
                "Native library selected: {id}={} (loaded and verified)",
                path.display()
            );
        }
    }
    Ok(())
}

fn show_config() -> Result<()> {
    let cfg = scarlett_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = scarlett_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = scarlett_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see scarlett.example.toml)"
    );
    Ok(all)
}
