//! Windowed, game-independent playback of a captured host D3D12 frame.
use super::*;
use std::time::Duration;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

struct Window(HWND);
impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.0);
        }
    }
}
fn pump(hwnd: HWND) -> bool {
    unsafe {
        let mut msg = MSG::default();
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            if msg.message == WM_QUIT {
                return false;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        IsWindow(Some(hwnd)).as_bool()
    }
}
fn title(hwnd: HWND, value: &str) {
    let wide: Vec<u16> = value.encode_utf16().chain(Some(0)).collect();
    unsafe {
        let _ = SetWindowTextW(hwnd, PCWSTR(wide.as_ptr()));
    }
}

/// Run the host replay, never load or execute the guest title.
pub fn run(
    folder: &Path,
    seconds: u32,
    warmup: u32,
    vsync: bool,
    debug: bool,
    adapter: Option<u32>,
    require_exact: bool,
    csv: &Path,
) -> Result<()> {
    anyhow::ensure!(
        (1..=3600).contains(&seconds) && warmup <= 300,
        "invalid duration"
    );
    let options = Options {
        debug,
        breadcrumbs: debug,
        ..Options::default()
    };
    let mut player = Player::load_on_adapter(folder, &options, adapter)?;
    let p = player
        .frame
        .presents
        .last()
        .cloned()
        .context("capture has no presented frame")?;
    let src = player
        .objects
        .get(&p.res)
        .context("missing presented resource")?
        .res
        .clone();
    let desc = unsafe { src.GetDesc() };
    anyhow::ensure!(
        desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && desc.DepthOrArraySize == 1
            && desc.MipLevels == 1
            && desc.SampleDesc.Count == 1,
        "unsupported presented resource layout"
    );
    anyhow::ensure!(
        matches!(
            desc.Format,
            DXGI_FORMAT_R8G8B8A8_UNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_R10G10B10A2_UNORM
                | DXGI_FORMAT_R16G16B16A16_FLOAT
        ),
        "unsupported swapchain format {:?}",
        desc.Format
    );
    let width = u32::try_from(desc.Width)?;
    let height = desc.Height;
    anyhow::ensure!(
        width > 0 && height > 0 && width <= 16384 && height <= 16384,
        "invalid image size"
    );
    let style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    };
    unsafe {
        AdjustWindowRect(&mut rect, style, false)?;
    }
    let window = Window(unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("STATIC"),
            w!("Sunward Graphics Benchmark"),
            style,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            None,
            None,
        )?
    });
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))? };
    let actual: IDXGIAdapter1 =
        unsafe { factory.EnumAdapterByLuid(player.device.GetAdapterLuid())? };
    let adapter_desc = unsafe { actual.GetDesc1()? };
    let adapter_name = String::from_utf16_lossy(&adapter_desc.Description)
        .trim_end_matches('\0')
        .to_owned();
    let mut allow_tearing = 0u32;
    if !vsync {
        if let Ok(f5) = factory.cast::<IDXGIFactory5>() {
            unsafe {
                let _ = f5.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&mut allow_tearing as *mut u32).cast(),
                    size_of::<u32>() as u32,
                );
            }
        }
    }
    let tearing = !vsync && allow_tearing != 0;
    println!(
        "adapter={adapter_name} vendor=0x{:04x} device=0x{:04x} vsync={vsync} allow_tearing={tearing}",
        adapter_desc.VendorId, adapter_desc.DeviceId
    );
    let swap: IDXGISwapChain3 = unsafe {
        factory
            .CreateSwapChainForHwnd(
                &player.worker.queue,
                window.0,
                &DXGI_SWAP_CHAIN_DESC1 {
                    Width: width,
                    Height: height,
                    Format: desc.Format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                    BufferCount: 2,
                    SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                    Flags: if tearing {
                        DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32
                    } else {
                        0
                    },
                    ..Default::default()
                },
                None,
                None,
            )?
            .cast()?
    };
    unsafe {
        let _ = ShowWindow(window.0, SW_SHOW);
    }
    let mut built = player.prepare(&options)?;
    let state = player.end.get(&p.res).cloned().unwrap_or(vec![COMMON]);
    let mut samples = Vec::new();
    let mut frames = 0u64;
    let mut warm = Instant::now();
    let mut measured = warmup == 0;
    let mut last_title = Instant::now();

    while pump(window.0) {
        if unsafe { IsIconic(window.0).as_bool() } {
            anyhow::bail!("benchmark window minimized; results invalid");
        }
        if !measured && warm.elapsed() >= Duration::from_secs(u64::from(warmup)) {
            measured = true;
            warm = Instant::now();
        }
        if measured && warm.elapsed() >= Duration::from_secs(u64::from(seconds)) {
            break;
        }
        let began = Instant::now();
        player.restore(true)?;
        player.fresh = false;
        let stamps = player.send(&mut built.0, &options)?;
        let mut lists = built.0.steps.iter().flat_map(|(_, l)| l);
        let first = lists.next().context("capture has no command lists")?;
        let last = lists.last().unwrap_or(first);
        let gpu_ms = stamps[last.last as usize].saturating_sub(stamps[first.first as usize]) as f64
            * 1000.0
            / player.frequency;
        let back: ID3D12Resource = unsafe { swap.GetBuffer(swap.GetCurrentBackBufferIndex())? };
        let (mut before, mut after) = (Vec::new(), Vec::new());
        gpu::moves(&src, &state, &[COPY_SOURCE], &mut before);
        gpu::moves(&back, &[COMMON], &[COPY_DEST], &mut before);
        gpu::moves(&src, &[COPY_SOURCE], &state, &mut after);
        gpu::moves(&back, &[COPY_DEST], &[COMMON], &mut after);
        player.worker.run(|list| unsafe {
            barriers(list, &before);
            list.CopyResource(&back, &src);
            barriers(list, &after);
        })?;
        unsafe {
            swap.Present(
                u32::from(vsync),
                if tearing {
                    DXGI_PRESENT_ALLOW_TEARING
                } else {
                    DXGI_PRESENT(0)
                },
            )
            .ok()?;
        }
        let wall_ms = began.elapsed().as_secs_f64() * 1000.0;
        if measured {
            frames += 1;
            samples.push((wall_ms, gpu_ms));
        }
        if last_title.elapsed() >= Duration::from_millis(250) {
            title(
                window.0,
                &format!(
                    "Sunward Benchmark | {}x{} | {:.1} replay FPS | {:.2} ms GPU | {} frames",
                    width,
                    height,
                    1000.0 / wall_ms.max(0.001),
                    gpu_ms,
                    frames
                ),
            );
            println!(
                "live phase={} frames={} replay_fps={:.2} gpu_ms={:.3} wall_ms={:.3}",
                if measured { "measure" } else { "warmup" },
                frames,
                1000.0 / wall_ms.max(0.001),
                gpu_ms,
                wall_ms
            );
            last_title = Instant::now();
        }
    }
    let measured_elapsed = warm.elapsed().as_secs_f64();
    player.worker.idle()?;
    let last_validation = if frames > 0 {
        player.picture_now()?
    } else {
        None
    };
    anyhow::ensure!(
        !samples.is_empty(),
        "benchmark cancelled before measured frames"
    );
    let mut output = String::from("frame,wall_ms,gpu_ms\n");
    for (i, (wall, gpu)) in samples.iter().enumerate() {
        use std::fmt::Write as _;
        writeln!(output, "{},{:.6},{:.6}", i + 1, wall, gpu)?;
    }
    std::fs::write(csv, output)?;
    let wall: f64 = samples.iter().map(|s| s.0).sum();
    let gpu: f64 = samples.iter().map(|s| s.1).sum();
    println!(
        "frames={frames} replay_fps={:.3} loop_fps={:.3} mean_gpu_ms={:.3}",
        frames as f64 / measured_elapsed,
        1000.0 * frames as f64 / wall,
        gpu / frames as f64
    );
    let mut sorted: Vec<f64> = samples.iter().map(|s| s.0).collect();
    sorted.sort_by(f64::total_cmp);
    println!(
        "wall_p50_ms={:.3} wall_p95_ms={:.3} wall_p99_ms={:.3}",
        percentile(&sorted, 50),
        percentile(&sorted, 95),
        percentile(&sorted, 99)
    );
    if let Some((psnr, exact, hash, _)) = last_validation {
        println!("output_exact={exact} psnr_db={psnr} hash={hash}");
        anyhow::ensure!(
            !require_exact || exact,
            "replayed output differs from capture"
        );
    } else {
        anyhow::bail!("no comparable output");
    }
    if let Some(q) = &player.info {
        let errors = debug_messages(q);
        anyhow::ensure!(errors.is_empty(), "D3D12 validation errors: {:?}", errors);
    }
    Ok(())
}

fn percentile(sorted: &[f64], percent: usize) -> f64 {
    sorted[(sorted.len() * percent).div_ceil(100).saturating_sub(1)]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearest_rank_percentiles() {
        let v = (1..=100).map(f64::from).collect::<Vec<_>>();
        assert_eq!(percentile(&v, 50), 50.0);
        assert_eq!(percentile(&v, 95), 95.0);
        assert_eq!(percentile(&v, 99), 99.0);
        assert_eq!(percentile(&[7.0], 99), 7.0);
    }
}
