//! Pre-title graphics smoke test. Reuses the production host, command
//! scheduler, compositor, presenter, fence verification and capture path.
//! No title code is entered and no game assets are invented.
use super::*;
use anyhow::{Context, Result, ensure};
use std::time::{Duration, Instant};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
const TARGET: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RENDER_TARGET;
const SAMPLE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

fn texture(host: &Host) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(WIDTH),
        Height: HEIGHT,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    resource(host, D3D12_HEAP_TYPE_DEFAULT, &desc, TARGET)
}

fn resource(
    host: &Host,
    heap: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource> {
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: descriptors are initialized; no resource is in use yet.
    unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: heap,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            None,
            &mut out,
        )?;
    }
    out.context("D3D12 returned no resource")
}

fn fence_target(host: &Host) -> u64 {
    *host.submitted.lock().unwrap_or_else(|e| e.into_inner())
}

fn verify_fence(host: &Host, prior: u64) -> Result<u64> {
    let target = fence_target(host);
    // SAFETY: plain queries of live objects.
    let observed = unsafe {
        host.device.GetDeviceRemovedReason()?;
        host.fence.GetCompletedValue()
    };
    ensure!(target > prior, "no Direct submission was signalled");
    ensure!(
        crate::fence_completion::reached(observed, target),
        "Direct fence incomplete: {observed}/{target}"
    );
    Ok(target)
}

/// A native Copy queue sends actual data to a default buffer; the production
/// Direct queue waits on its fence and copies the data back. This checks the
/// queue-to-queue dependency without requiring a title texture or guest ABI.
fn copy_roundtrip(host: &Host) -> Result<()> {
    const N: usize = 4096;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: N as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let upload = resource(
        host,
        D3D12_HEAP_TYPE_UPLOAD,
        &desc,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    let gpu = resource(
        host,
        D3D12_HEAP_TYPE_DEFAULT,
        &desc,
        D3D12_RESOURCE_STATE_COMMON,
    )?;
    let back = resource(
        host,
        D3D12_HEAP_TYPE_READBACK,
        &desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let expected: [u8; N] = std::array::from_fn(|i| (i.wrapping_mul(37) ^ (i >> 4)) as u8);
    let list = host.new_list()?;
    let prior = fence_target(host);
    let start = Instant::now();
    // SAFETY: all resources and queues are owned here. Copy queue resources
    // are kept alive through the verified dependent Direct fence.
    unsafe {
        let mut data = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut data))?;
        ensure!(!data.is_null(), "upload mapping was null");
        std::ptr::copy_nonoverlapping(expected.as_ptr(), data.cast::<u8>(), N);
        upload.Unmap(0, None);
        let queue: ID3D12CommandQueue =
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
        let allocator: ID3D12CommandAllocator = host
            .device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
        let copy: ID3D12GraphicsCommandList =
            host.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        copy.CopyBufferRegion(&gpu, 0, &upload, 0, N as u64);
        copy.Close()?;
        let native: ID3D12CommandList = copy.cast()?;
        queue.ExecuteCommandLists(&[Some(native)]);
        // On signal/wait failure the CLI process is terminal. Do not return
        // live allocations to a reusable pool or continue to submit work.
        if let Err(e) = queue
            .Signal(&fence, 1)
            .and_then(|_| host.queue.Wait(&fence, 1))
        {
            fail(format_args!("smoke Copy/Direct dependency failed: {e}"));
        }
        list.list.CopyBufferRegion(&back, 0, &gpu, 0, N as u64);
        list.mark_native_recording();
        list.close();
        host.execute_sync_internal(&list);
        verify_fence(host, prior)?;
        ensure!(
            crate::fence_completion::reached(fence.GetCompletedValue(), 1),
            "Copy fence incomplete"
        );
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped))?;
        ensure!(!mapped.is_null(), "readback mapping was null");
        let equal = std::slice::from_raw_parts(mapped.cast::<u8>(), N) == expected;
        back.Unmap(0, None);
        ensure!(equal, "Copy/Direct readback mismatch");
    }
    println!(
        "SMOKE copy_direct bytes={N} verified=true elapsed_ms={:.3}",
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}

fn bar(frame: u32) -> i32 {
    ((frame * 7) % (WIDTH - 48)) as i32
}

fn sample_points(frame: u32) -> [(u32, u32, [u8; 4]); 4] {
    [
        (WIDTH / 8, HEIGHT / 4, [32, 64, 128, 255]),
        (WIDTH / 2, HEIGHT / 4, [16, 160, 64, 255]),
        (7 * WIDTH / 8, HEIGHT / 4, [0, 64, 255, 255]),
        (bar(frame) as u32 + 24, HEIGHT - 40, [255, 191, 0, 255]),
    ]
}

fn verified_pixels(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u32,
) -> Result<()> {
    let f = footprint.Footprint;
    ensure!(
        f.Width == WIDTH && f.Height == HEIGHT && f.Format == FORMAT && f.RowPitch >= WIDTH * 4,
        "unexpected smoke readback footprint"
    );
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the Direct fence was verified. Coordinates are within the
    // footprint, and the capture helper allocated that entire footprint.
    unsafe {
        buffer.Map(0, None, Some(&mut mapped))?;
        ensure!(!mapped.is_null(), "smoke readback mapping was null");
        let actual = sample_points(frame).map(|(x, y, _)| {
            let at = footprint.Offset as usize + y as usize * f.RowPitch as usize + x as usize * 4;
            std::ptr::read_unaligned(mapped.cast::<u8>().add(at).cast::<[u8; 4]>())
        });
        buffer.Unmap(0, None);
        let expected = sample_points(frame).map(|(_, _, p)| p);
        ensure!(
            actual
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .all(|(a, b)| a.abs_diff(*b) <= 2),
            "smoke pixel mismatch: expected {expected:?}, got {actual:?}"
        );
        println!("SMOKE pixels frame={frame} rgba={actual:?} verified=true");
    }
    Ok(())
}

fn present_count(host: &Host) -> Result<u32> {
    let presenter = host.presenter.lock().unwrap_or_else(|e| e.into_inner());
    let p = presenter.as_ref().context("no smoke swap chain")?;
    // SAFETY: the live swap chain and window are owned by the host.
    unsafe {
        ensure!(IsWindow(Some(p.hwnd)).as_bool(), "smoke window closed");
        Ok(p.swap_chain.GetLastPresentCount()?)
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.
}

/// Run only after successful title mapping/binding. The same D3D12 host
/// creates resources and submits lists as in a real title run.
pub fn run(frames: u32) -> Result<()> {
    ensure!((1..=600).contains(&frames), "smoke frames must be 1..=600");
    let host = host().context("SunWard D3D12 host unavailable")?;
    let c = host.capabilities();
    println!(
        "SMOKE host shader_model={:#x} mesh_tier={} ray_tier={} guest_entry=not_called",
        c.shader_model, c.mesh_tier, c.ray_tier
    );
    copy_roundtrip(host).context("native Copy/Direct smoke")?;
    let (base, overlay, output) = (texture(host)?, texture(host)?, texture(host)?);
    let mut composer = crate::compose::Composer::new(host, FORMAT)?;
    let list = host.new_list()?;
    {
        let mut p = host.presenter.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(p.is_none(), "smoke mode requires a fresh host");
        let presenter = host.presenter(WIDTH, HEIGHT, FORMAT)?;
        // SAFETY: a live fallback window owned by the host.
        unsafe {
            SetWindowTextW(
                presenter.hwnd,
                w!("SunWard - GPU Smoke Test (no guest execution)"),
            )?;
        }
        *p = Some(presenter);
    }
    let initial = present_count(host)?;
    let mut timings = Vec::with_capacity(frames as usize);
    let mut prepare_ms = 0.;
    let mut submit_ms = 0.;
    let mut present_ms = 0.;
    let mut settle_ms = 0.;
    for frame in 1..=frames {
        let began = Instant::now();
        if frame != 1 {
            list.reset();
        }
        let prior = fence_target(host);
        let cmds = &list.list;
        // SAFETY: all textures are owned here and remain live until each
        // Direct submission and present has completed. Composer has one
        // descriptor slot, reused only after verified completion.
        let readback = unsafe {
            let b = host.rtv(Some(&base), None);
            let o = host.rtv(Some(&overlay), None);
            cmds.ClearRenderTargetView(b, &[0.125, 0.25, 0.5, 1.], None);
            cmds.ClearRenderTargetView(o, &[0., 0., 0., 0.], None);
            for (rect, color) in [
                (
                    RECT {
                        left: (WIDTH / 3) as i32,
                        top: 0,
                        right: (2 * WIDTH / 3) as i32,
                        bottom: (HEIGHT - 80) as i32,
                    },
                    [0., 0.5, 0., 0.5],
                ),
                (
                    RECT {
                        left: (2 * WIDTH / 3) as i32,
                        top: 0,
                        right: WIDTH as i32,
                        bottom: (HEIGHT - 80) as i32,
                    },
                    [0., 0.25, 1., 1.],
                ),
                (
                    RECT {
                        left: bar(frame),
                        top: (HEIGHT - 56) as i32,
                        right: bar(frame) + 48,
                        bottom: (HEIGHT - 24) as i32,
                    },
                    [1., 0.75, 0., 1.],
                ),
            ] {
                cmds.ClearRenderTargetView(o, &color, Some(&[rect]));
            }
            cmds.ResourceBarrier(&[
                transition(&base, TARGET, SAMPLE),
                transition(&overlay, TARGET, SAMPLE),
            ]);
            composer.record(
                host,
                0,
                cmds,
                [(&base, FORMAT), (&overlay, FORMAT)],
                &output,
                (WIDTH, HEIGHT),
            )?;
            cmds.ResourceBarrier(&[
                transition(&base, SAMPLE, TARGET),
                transition(&overlay, SAMPLE, TARGET),
            ]);
            if frame == 1 || frame == frames {
                cmds.ResourceBarrier(&[transition(
                    &output,
                    TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let read = crate::capture::read_back(&host.device, cmds, &output)
                    .context("smoke GPU readback allocation")?;
                cmds.ResourceBarrier(&[transition(
                    &output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    TARGET,
                )]);
                Some(read)
            } else {
                None
            }
        };
        list.mark_native_recording();
        list.close();
        let recorded = Instant::now();
        host.execute_sync_internal(&list);
        verify_fence(host, prior)?;
        let submitted = Instant::now();
        if let Some((buffer, footprint)) = readback {
            verified_pixels(&buffer, &footprint, frame)?;
            // Optional PNG uses the production capture writer.
            if crate::capture::folder().is_some() {
                crate::capture::save_read_back(u64::from(frame), &buffer, &footprint);
            }
        }
        let prior = fence_target(host);
        let before_present = Instant::now();
        host.present(&output, TARGET.0 as u32, u64::from(frame))
            .context("smoke present failed")?;
        let presented = Instant::now();
        settle_for_present();
        verify_fence(host, prior)?;
        let ended = Instant::now();
        ensure!(
            present_count(host)?.wrapping_sub(initial) == frame,
            "DXGI present count did not advance to frame {frame}"
        );
        prepare_ms += ms(recorded - began);
        submit_ms += ms(submitted - recorded);
        present_ms += ms(presented - before_present);
        settle_ms += ms(ended - presented);
        timings.push(ms(ended - began));
        // Keep the animated test visible; exclude the deliberate pacing from
        // measured work. This is not a guest FPS benchmark.
        if let Some(left) = Duration::from_millis(16).checked_sub(began.elapsed()) {
            std::thread::sleep(left);
        }
    }
    timings.sort_by(f64::total_cmp);
    let n = f64::from(frames);
    let p95 = timings[(frames as usize * 95).div_ceil(100) - 1];
    println!(
        "SMOKE PASS frames={frames} dxgi_presents={frames} pixel_readback=verified copy_direct=verified guest_entry=not_called"
    );
    println!(
        "SMOKE timing_ms record_mean={:.3} submit_sync_mean={:.3} present_mean={:.3} settle_mean={:.3} work_p95={p95:.3}",
        prepare_ms / n,
        submit_ms / n,
        present_ms / n,
        settle_ms / n
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn animated_sample_stays_inside_the_bar() {
        for frame in 1..=600 {
            let points = sample_points(frame);
            assert!(points.iter().all(|&(x, y, _)| x < WIDTH && y < HEIGHT));
            assert_eq!(points[3].0, bar(frame) as u32 + 24);
        }
    }
}
