use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

static RETIRED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

pub fn configure_retired(exe: &Path, names: &[String]) -> Result<()> {
    let root = exe.parent().unwrap_or(Path::new("."));
    let mut validated = Vec::new();
    for name in names {
        let name = name.to_ascii_lowercase();
        anyhow::ensure!(
            name.ends_with(".dll") && !name.contains(['/', '\\', ':']),
            "retired Xbox module must be a DLL basename"
        );
        anyhow::ensure!(
            scarlett_hle::registry().iter().any(|m| m.serves(&name))
                && !scarlett_hle::HostPolicy::default().allows(&name),
            "retired Xbox module has no exclusive HLE adapter: {name}"
        );
        anyhow::ensure!(
            !root.join(&name).exists() && !root.join("libraries").join("xbox").join(&name).exists(),
            "retired Xbox module still present in title search paths: {name}"
        );
        anyhow::ensure!(
            !validated.contains(&name),
            "duplicate retired module: {name}"
        );
        println!("retired Xbox DLL {name}: HLE only");
        validated.push(name);
    }
    RETIRED
        .set(validated)
        .map_err(|_| anyhow::anyhow!("retirement policy already configured"))
}

#[cfg(windows)]
fn audit_retired(imports: &[scarlett_pe::ImportModule], importer: &str) -> Result<()> {
    let Some(retired) = RETIRED.get() else {
        return Ok(());
    };
    let resolver = scarlett_hle::HleResolver::new(scarlett_hle::HostPolicy::none());
    for m in imports {
        if !retired.iter().any(|n| n.eq_ignore_ascii_case(&m.dll)) {
            continue;
        }
        for entry in &m.entries {
            anyhow::ensure!(
                resolver.classify(&m.dll, &entry.symbol) == Some(scarlett_loader::Provenance::Hle),
                "{importer}: retired import {}!{} has no HLE implementation",
                m.dll,
                entry.symbol
            );
        }
        println!(
            "retired imports {importer}: {} {} HLE",
            m.dll,
            m.entries.len()
        );
    }
    Ok(())
}

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "SCARLETT_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
    smoke_test: Option<u32>,
) -> Result<()> {
    use scarlett_hle::{HleResolver, HostPolicy};
    use scarlett_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};
    use crate::script_hook::GameIntegrationV1;
    use std::sync::{Arc, Mutex};

    if execute {
        check_cpu_features()?;
    }
    // A title that relaunched itself: the old process must be gone first.
    scarlett_hle::modules::lifecycle::wait_for_previous();
    let cfg = scarlett_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = scarlett_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build_blake3 = hash.to_string();
    match scarlett_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    scarlett_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = scarlett_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let image_name = prepared.file_name();
    drop(prepared);
    drop(original);
    // Select the platform from the title ABI before binding or running code.
    // The historical CLI console option is only for legacy title images.
    let native_pc = scarlett_hle::modules::pc_memory::configure_title_memory_abi(
        &image.info().imports, &image.info().delay_imports,
    );
    let legacy = if native_pc {
        None
    } else {
        Some(match console {
            Console::SeriesX => scarlett_hle::console::Console::SeriesX,
            Console::SeriesS => scarlett_hle::console::Console::SeriesS,
        })
    };
    scarlett_hle::console::set(legacy);
    println!("platform       {}", legacy.map_or("Windows PC", |c| c.name()));
    if native_pc {
        println!("memory         native PC accounting (PcMemoryStatisticsV5)");
    }
    scarlett_hle::runtime::set_main_image(image.base());
    scarlett_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::for_title(title_dir)
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let mut native_fidelityfx_loaded = false;
    let mut native_bvh_loaded = false;
    let mut native_video_loaded = false;
    let mut native_texture_loaded = false;
    if let Some(path) = resolver.host.packaged_path(title_dir, "PcFidelityFX.dll") {
        resolver
            .host
            .load_packaged(title_dir, "PcFidelityFX.dll")
            .with_context(|| format!("loading native FidelityFX provider {}", path.display()))?;
        println!("{:<15}{}", "native FidelityFX", path.display());
        native_fidelityfx_loaded = true;
    }
    if let Some(path) = resolver.host.packaged_path(title_dir, "PcBvhBuilder.dll") {
        resolver
            .host
            .load_packaged(title_dir, "PcBvhBuilder.dll")
            .with_context(|| format!("loading native BVH provider {}", path.display()))?;
        println!("{:<15}{}", "native BVH", path.display());
        native_bvh_loaded = true;
    }
    if !strict {
        for (dll, label) in [
            ("BinkPcBridge.dll", "native video"),
            ("pctex.dll", "native texture"),
        ] {
            if image
                .info()
                .imports
                .iter()
                .chain(&image.info().delay_imports)
                .any(|module| module.dll.eq_ignore_ascii_case(dll))
            {
                resolver
                    .host
                    .load_packaged(title_dir, dll)
                    .with_context(|| format!("loading packaged {dll}"))?;
                println!(
                    "{label:<15}{}",
                    title_dir.join("libraries").join(dll).display()
                );
                if dll.eq_ignore_ascii_case("BinkPcBridge.dll") {
                    native_video_loaded = true;
                } else if dll.eq_ignore_ascii_case("pctex.dll") {
                    native_texture_loaded = true;
                }
            }
        }
    }
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = scarlett_hle::runtime::Title::from_manifest(&manifest);
    let slot = scarlett_core::saves::slot_from_env()?;
    let title_rel = format!("{:08X}", title.id);
    // Slot `default` is the pre-slot place while that holds the saves and no
    // `slots/default` exists (so an accepted profile stays accepted).
    let pre_slot =
        scarlett_core::saves::default_is_pre_slot(&cfg.data_subdir(&title_rel)?, slot.as_deref());
    let rel = if pre_slot {
        Path::new(&title_rel).join("storage")
    } else {
        scarlett_core::saves::storage(Path::new(&title_rel), slot.as_deref())?
    };
    let storage = cfg.data_subdir(&rel.to_string_lossy().replace('\\', "/"))?;
    println!(
        "title          {:08X}, save slot {}{}, storage {} ({} MB)",
        title.id,
        slot.as_deref().unwrap_or("(none)"),
        if pre_slot { " (pre-slot location)" } else { "" },
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    scarlett_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    scarlett_hle::modules::files::mount_at('T', &temp);
    scarlett_hle::runtime::set_title(scarlett_hle::runtime::Title { storage, ..title });

    let organized = title_dir.join("libraries").join("xbox");
    let dll_dir = if organized.is_dir() {
        organized.as_path()
    } else {
        title_dir
    };
    println!("title DLL dir  {}", dll_dir.display());
    audit_retired(&image.info().imports, "main image")?;
    audit_retired(&image.info().delay_imports, "main image delay")?;
    let dlls = scarlett_loader::load_title_dlls(image.info(), dll_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        scarlett_hle::runtime::set_image_path(
            dll.base(),
            &scarlett_loader::title_dll_path(dll_dir, name),
        );
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor SunWardEngine provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            dll_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (Grand Theft Auto VI 1.0.2.1 at +0x2237178 during
        // System Init, #930) with nothing saying why. Stubs only if asked for.
        if smoke_test.is_some() || (execute && matches!(unimplemented, Unimplemented::Trap)) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the movie skipper when
    // SCARLETT_SKIP_BINK asks for it (bound as before otherwise).
    if execute {
        if let Err(error) = crate::script_hook::install_no_intro(exe) {
            eprintln!("SunwardNoIntro unavailable: {error:#}");
        }
    }
    let with_dlls = scarlett_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let with_dlls = scarlett_hle::modules::ffx_trace::TraceFidelityFx { inner: &with_dlls };
    #[derive(Default, Clone, Copy)]
    struct BindingTotals {
        hle: usize,
        host: usize,
        title: usize,
        missing: usize,
    }
    let binding_totals = Arc::new(Mutex::new(BindingTotals::default()));
    let totals_for_show = Arc::clone(&binding_totals);
    let show = move |name: &str, report: BindReport| {
        {
            let mut totals = totals_for_show.lock().unwrap_or_else(|e| e.into_inner());
            totals.hle += report.hle;
            totals.host += report.host;
            totals.title += report.title;
            totals.missing += report.missing.len();
        }
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        audit_retired(&dll.info().imports, name)?;
        audit_retired(&dll.info().delay_imports, name)?;
        let report = dll.bind_imports(&with_dlls, policy)?;
        show(name, report);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    let report = image.bind_imports(&with_dlls, policy)?;
    let main_binding = (report.hle, report.host, report.title, report.missing.len());
    let main_missing_modules: Vec<String> = report.missing.iter()
        .map(|m| m.dll.to_ascii_lowercase()).collect();
    show(&exe_name, report);
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { scarlett_loader::write_sites::apply_asked(&image_name, image.base(), size) };
    }
    // The output size and render scale (SCARLETT_OUTPUT, SCARLETT_RENDER_SCALE,
    // SCARLETT_UPSCALER, or the SCARLETT_* names; each off without it).
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { scarlett_loader::resolution::apply_asked(image.base(), size) };
    }
    if let Some(frames) = smoke_test {
        // The shared binding accumulator already includes the main image and every title DLL.
        let missing_imports = binding_totals.lock().unwrap_or_else(|e| e.into_inner()).missing;
        anyhow::ensure!(
            missing_imports == 0,
            "title smoke preflight: {missing_imports} unresolved imports"
        );
        println!(
            "SMOKE title={} imports_missing=0 guest_entry=not_called",
            exe.display()
        );
        #[cfg(feature = "diagnostics")]
        {
            return scarlett_hle::title_gpu_smoke(frames);
        }
        #[cfg(not(feature = "diagnostics"))]
        anyhow::bail!("--smoke-test requires a diagnostics build");
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    // The PC menu bridge validates this build's UI vtables and function
    // signatures before installing an in-memory hook; the guest file is untouched.
    // SAFETY: the complete image stays mapped and no guest code has run.
    let (scaleform_connected, native_input_connected, prompts_connected, frontend_connected) =
        unsafe {
            (
                scarlett_hle::modules::gameinput::scaleform::install(
                    image.base(), image.info().size_of_image as usize),
                scarlett_hle::modules::gameinput::native_input::install(
                    image.base(), image.info().size_of_image as usize),
                scarlett_hle::modules::gameinput::prompts::install(
                    image.base(), image.info().size_of_image as usize),
                scarlett_hle::modules::gameinput::install_native_frontend_probe(
                    image.base(), image.info().size_of_image as usize),
            )
        };
    scarlett_loader::report_crashes();
    scarlett_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    scarlett_hle::runtime::use_console_timers();

    let totals = *binding_totals.lock().unwrap_or_else(|e| e.into_inner());
    let dependency_hle = totals.hle.saturating_sub(main_binding.0);
    let dependency_host = totals.host.saturating_sub(main_binding.1);
    let dependency_title = totals.title.saturating_sub(main_binding.2);
    let dependency_missing = totals.missing.saturating_sub(main_binding.3);
    let info = image.info();
    let main_module_bound = |name: &str| {
        info.imports.iter().chain(&info.delay_imports).any(|module| !module.entries.is_empty() && module.dll.eq_ignore_ascii_case(name))
            && !main_missing_modules.iter().any(|dll| dll.eq_ignore_ascii_case(name))
    };
    let mut integration = GameIntegrationV1::default();
    integration.flags = crate::script_hook::GAME_REPORT_COMPLETE;
    if info.codeview.is_some() {
        integration.flags |= crate::script_hook::GAME_CODEVIEW_PRESENT;
    }
    if native_pc {
        integration.flags |= crate::script_hook::GAME_PC_PROFILE;
    }
    integration.machine = u32::from(info.machine);
    integration.image_base = info.image_base;
    integration.image_size = info.size_of_image;
    integration.entry_rva = info.entry_rva;
    integration.import_modules = info.imports.iter().chain(&info.delay_imports)
        .map(|module| module.dll.to_ascii_lowercase())
        .collect::<std::collections::BTreeSet<_>>().len() as u32;
    integration.imports_total = (main_binding.0+main_binding.1+main_binding.2+main_binding.3) as u32;
    integration.imports_hle = main_binding.0 as u32;
    integration.imports_host = main_binding.1 as u32;
    integration.imports_title = main_binding.2 as u32;
    integration.imports_missing = main_binding.3 as u32;
    integration.dependency_modules = dlls.len() as u32;
    integration.dependency_imports_hle = dependency_hle as u32;
    integration.dependency_imports_host = dependency_host as u32;
    integration.dependency_imports_title = dependency_title as u32;
    integration.dependency_imports_missing = dependency_missing as u32;
    integration.dependency_imports_total =
        (dependency_hle + dependency_host + dependency_title + dependency_missing) as u32;
    integration.export_count = info.exports.len() as u32;
    integration.delay_import_count = info.delay_imports.iter()
        .map(|module| module.entries.len()).sum::<usize>() as u32;
    integration.tls_callback_count = info.tls.as_ref()
        .map(|tls| tls.callback_rvas.len()).unwrap_or(0) as u32;
    if info.exports.iter().any(|export| export.name.as_deref() == Some("__PcAllocationHooks__")) {
        integration.export_flags |= crate::script_hook::EXPORT_PC_ALLOCATION_HOOKS;
    }
    if scaleform_connected { integration.features |= crate::script_hook::FEATURE_SCALEFORM_UI; }
    if native_input_connected { integration.features |= crate::script_hook::FEATURE_NATIVE_INPUT; }
    if prompts_connected { integration.features |= crate::script_hook::FEATURE_PROMPTS; }
    if frontend_connected { integration.features |= crate::script_hook::FEATURE_NATIVE_FRONTEND; }
    if native_pc && main_module_bound("pcvm.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_MEMORY;
    }
    if main_module_bound("pcgfx.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_GRAPHICS;
    }
    if main_module_bound("pcds.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_DSP;
    }
    if main_module_bound("pcio.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_STORAGE;
    }
    if main_module_bound("pcop.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_OPUS;
    }
    if main_module_bound("pcau.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_AUDIO;
    }
    if main_module_bound("GameInput.dll") {
        integration.features |= crate::script_hook::FEATURE_GAMEINPUT;
    }
    if native_texture_loaded && main_module_bound("pctex.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_TEXTURE;
    }
    if native_bvh_loaded && main_module_bound("PcBvhBuilder.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_BVH;
    }
    if native_fidelityfx_loaded && main_module_bound("PcFidelityFX.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_FIDELITYFX;
    }
    if native_video_loaded && main_module_bound("BinkPcBridge.dll") {
        integration.features |= crate::script_hook::FEATURE_PC_VIDEO;
    }
    if main_module_bound("libHttpClient.dll")
        && dlls.iter().any(|(name, _)| name.eq_ignore_ascii_case("libHttpClient.dll"))
    {
        integration.features |= crate::script_hook::FEATURE_HTTP;
    }
    fn copy_ascii<const N: usize>(dst: &mut [i8; N], value: &str) {
        let bytes = value.as_bytes();
        let count = bytes.len().min(N.saturating_sub(1));
        for (target, source) in dst.iter_mut().zip(bytes.iter()).take(count) {
            *target = *source as i8;
        }
    }
    copy_ascii(&mut integration.build_blake3, &build_blake3);
    if let Some(codeview) = &info.codeview {
        copy_ascii(&mut integration.codeview_key, &codeview.symbol_key());
    }
    println!(
        "game API       imports {}/{} (HLE {}, host {}, title {}, missing {}); {} adapter features",
        integration.imports_total - integration.imports_missing,
        integration.imports_total,
        integration.imports_hle,
        integration.imports_host,
        integration.imports_title,
        integration.imports_missing,
        integration.features.count_ones()
    );
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: dll_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    scarlett_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, &show).map_err(|e| format!("{e:#}"))
    }));
    // Register the bridge before the title starts. The Hook itself is loaded
    // lazily from the first guest frame, so Init/Tick/Shutdown share its thread.
    if let Err(error) = crate::script_hook::install(exe, integration) {
        eprintln!("Script Hook VI unavailable: {error:#}");
    }

    crate::extra_libraries::preload();
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &scarlett_loader::LoadedImage, cfg: &scarlett_core::Config) {
    scarlett_loader::dump_stacks_on_schedule();
    scarlett_loader::profile_on_schedule(scarlett_hle::frame_phase);
    scarlett_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `SCARLETT_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("SCARLETT_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    scarlett_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `SCARLETT_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("SCARLETT_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("SunWardEngine: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `SCARLETT_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (Grand Theft Auto VI: 30 s) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("SCARLETT_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &scarlett_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !scarlett_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: scarlett_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: scarlett_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, scarlett_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, scarlett_loader::BindReport),
    ) -> Result<Option<usize>> {
        use scarlett_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = scarlett_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = scarlett_hle::HleResolver::new(self.host.clone());
                let old = scarlett_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = scarlett_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports of DLLs loaded later too
                // (SCARLETT_SKIP_BINK; bound as before otherwise).
                let resolver = scarlett_hle::modules::bink::SkipMovies { inner: &resolver };
                let resolver =
                    scarlett_hle::modules::ffx_trace::TraceFidelityFx { inner: &resolver };
                for (name, dll) in &new {
                    audit_retired(&dll.info().imports, name)?;
                    audit_retired(&dll.info().delay_imports, name)?;
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(
                        dll.base(),
                        &scarlett_loader::title_dll_path(&self.title_dir, name),
                    );
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console, _: Option<u32>) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
