use super::*;

#[test]
fn front_fills_need_the_opt_in_and_the_correct_order() {
    let p = Does::Placed {
        dst: 2000,
        src: 3000,
        len: 64,
    };
    let before = [fill(2032, 64, true), p];
    assert_eq!(
        submission_plan(&before, 2, false, false),
        Err(BEHIND_PLACED)
    );
    assert_eq!(
        submission_plan(&before, 2, false, true),
        Ok((vec![(0, 0)], true))
    );
    assert_eq!(
        submission_plan(&[p, fill(2032, 64, true)], 2, false, true),
        Err(BEHIND_PLACED)
    );
    assert_eq!(
        submission_plan(
            &[fill(2032, 64, true), p, fill(2048, 8, true)],
            2,
            false,
            true
        ),
        Err(BEHIND_PLACED)
    );
    // Touching endpoints and unrelated operations keep the old plan.
    let apart = [fill(2064, 4, true), p];
    assert_eq!(
        submission_plan(&apart, 2, false, true),
        Ok((vec![(0, 0)], false))
    );
}

#[test]
fn front_fills_refuse_a_copy_added_by_dependency_closure() {
    let p = Does::Placed {
        dst: 2000,
        src: 4000,
        len: 64,
    };
    let does = [fill(2032, 8, true), copy(2032, 5000, 8, false), p];
    // The broader existing ordering mode accepts this shape. Our
    // permission must inspect the whole closure, not just asked steps.
    assert!(plan(&does, 2, true, &mut None).is_ok());
    assert_eq!(
        submission_plan(&does, 2, false, true),
        Err("a title copy would move ahead of a placed copy's preparation")
    );
    // A chosen copy that feeds a placed upload source is also refused.
    let does = [copy(4000, 5000, 64, true), p];
    assert!(plan(&does, 2, true, &mut None).is_ok());
    assert!(submission_plan(&does, 2, false, true).is_err());
}

#[test]
fn front_fill_alias_guard_checks_every_overlapping_destination() {
    let p = |dst, len, shadow| PlacedUse {
        src: 500,
        dst,
        len,
        shadow,
        wait: PlacedWait::None,
    };
    let same = [p(100, 20, 7), p(120, 20, 7), p(140, 10, 8)];
    assert!(placed_fill_aliases(7, 100, 140, &same));
    assert!(
        !placed_fill_aliases(8, 100, 140, &same),
        "equal guest addresses do not imply the same Shadow"
    );
    let one_alias = [p(100, 20, 7), p(120, 20, 8)];
    assert!(
        !placed_fill_aliases(7, 100, 140, &one_alias),
        "checking only the first placed copy is insufficient"
    );
    assert!(
        placed_fill_aliases(7, 100, 120, &one_alias),
        "half-open endpoints do not overlap"
    );
}

#[test]
fn front_fills_refuse_replayed_native_recordings() {
    assert!(distinct_recordings([10, 20, 30]));
    assert!(!distinct_recordings([10, 20, 10]));
    assert!(!distinct_recordings([10, 10]));
}

#[test]
fn front_fills_keep_other_alias_refreshes_behind_their_writers() {
    let same = [(7, 100, 108)];
    let alias = [(8, 100, 108)];
    assert_eq!(
        front_refreshes_clear(same, &[(100, 104, Some(7))], 16),
        Some(true)
    );
    assert_eq!(
        front_refreshes_clear(alias, &[(100, 104, Some(7))], 16),
        Some(false)
    );
    assert_eq!(
        front_refreshes_clear(same, &[(100, 104, None)], 16),
        Some(false)
    );
    assert_eq!(
        front_refreshes_clear(same, &[(100, 104, Some(7)), (104, 108, Some(8))], 16),
        Some(false)
    );
    assert_eq!(
        front_refreshes_clear(alias, &[(108, 112, Some(7))], 16),
        Some(true)
    );
    assert_eq!(
        front_refreshes_clear(same, &[(100, 104, Some(7))], 0),
        None,
        "exhaustion must keep the wait"
    );
    let apart = [(7, 0, 4), (7, 100, 104)];
    assert_eq!(
        front_refreshes_clear(apart, &[(50, 54, Some(8))], 16),
        Some(false),
        "an outstanding writer can lie only in the hole Batch coalesces"
    );
    let original = [(7, 0, 4)];
    let generated = [(7, 100, 104)];
    assert_eq!(
        front_refreshes_clear(
            original.into_iter().chain(generated),
            &[(50, 54, Some(8))],
            16
        ),
        Some(false),
        "the own list's generated fill-source refresh must participate too"
    );
}

#[test]
fn front_fills_do_not_bypass_a_placed_upload_source_wait() {
    let p = Does::Placed {
        dst: 100,
        src: 500,
        len: 4,
    };
    let does = [fill(100, 4, true), p];
    let (chosen, relaxed) = submission_plan(&does, 2, false, true).unwrap();
    assert!(relaxed);
    let placed = [PlacedUse {
        src: 500,
        dst: 100,
        len: 4,
        shadow: 7,
        wait: PlacedWait::Source,
    }];
    assert!(placed_fill_aliases(7, 100, 104, &placed));
    assert!(!front_cpu_reads_clear(
        &does,
        &chosen,
        &[(100, 104), (500, 504)],
        &placed
    ));
}

#[test]
fn front_fills_leave_every_retained_cpu_reader_guarded() {
    let p = Does::Placed {
        dst: 100,
        src: 500,
        len: 4,
    };
    let placed = [PlacedUse {
        src: 500,
        dst: 100,
        len: 4,
        shadow: 7,
        wait: PlacedWait::Readers,
    }];
    let good = [fill(100, 4, true), p];
    let (chosen, _) = submission_plan(&good, 2, false, true).unwrap();
    assert!(front_cpu_reads_clear(
        &good,
        &chosen,
        &[(100, 104)],
        &placed
    ));
    // Step::Host is a Read with asked:false. It cannot see the pending
    // placed result just because the earlier selected fill moved.
    let bad = [
        fill(100, 4, true),
        p,
        Does::Read {
            from: 100,
            to: 104,
            asked: false,
        },
    ];
    let (chosen, _) = submission_plan(&bad, 2, false, true).unwrap();
    assert!(!front_cpu_reads_clear(
        &bad,
        &chosen,
        &[(100, 104)],
        &placed
    ));
    let apart = [
        fill(100, 4, true),
        p,
        Does::Read {
            from: 104,
            to: 108,
            asked: false,
        },
    ];
    let (chosen, _) = submission_plan(&apart, 2, false, true).unwrap();
    assert!(front_cpu_reads_clear(
        &apart,
        &chosen,
        &[(100, 104)],
        &placed
    ));
    assert!(
        !front_cpu_reads_clear(&apart, &chosen, &[(100, 104)], &[]),
        "native step metadata must still match the plan"
    );
}

/// A small actual-GPU regression, in a fresh WARP process. The first
/// flight writes word 0. A selected fill reads words 0 and 1 before a
/// placed copy changes word 1. That placed copy is free to update title
/// memory during preparation, so a later refresh must not corrupt the
/// fill's pre-copy value. A native copy reads both the filled buffer and
/// the destination after the placed copy; only checked completion is
/// followed by CPU inspection.
#[cfg(feature = "diagnostics")]
fn front_fill_readback(alias: bool) {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
        IDXGIFactory4,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    let _turn = crate::indirect::tests::warp_turn();
    assert!(
        crate::host::made_host().is_none(),
        "run one ignored test in a fresh process"
    );
    assert_eq!(std::env::var("SCARLETT_D3D12_WARP").as_deref(), Ok("1"));
    for (name, value) in [
        ("SCARLETT_RELAY", "2"),
        ("SCARLETT_CARD_STEPS", "2"),
        ("SCARLETT_WINDOW_KB", "4096"),
    ] {
        assert_eq!(std::env::var(name).as_deref(), Ok(value), "{name}");
    }
    assert!(
        std::env::var_os("SCARLETT_GPU_TIMING").is_none(),
        "the baseline treats presence as synchronous"
    );
    for name in [
        "SCARLETT_GPU_PROFILE",
        "SCARLETT_CARD_SPANS",
        "SCARLETT_INPLACE",
        "SCARLETT_CARD_BUFFERS",
        "SCARLETT_FILL_TITLE",
        "SCARLETT_KEEP_SNAPSHOTS",
    ] {
        assert_eq!(
            std::env::var(name).as_deref(),
            Ok("0"),
            "{name} must be explicitly zero"
        );
    }
    assert!(
        !alias || front_fills(),
        "the distinct-Shadow check requires the opt-in"
    );
    assert!(
        !placed_order(),
        "the control must not exercise the broader placed-order mode"
    );
    let host = host().expect("a WARP device is required");
    assert!(relay_exact() && late_free_present() && stage() == 2);
    // SAFETY: queries of the live host device's adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .unwrap();
        assert_ne!(
            adapter.GetDesc1().unwrap().Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
            0
        );
    }
    // VirtualAlloc write-watch flag; this windows-sys module omits the constant.
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 64 << 10;
    const INITIAL_A: u32 = 0x1234_5678;
    const INITIAL_B: u32 = 0x2345_6789;
    const FLIGHT: u32 = 0x51a7_c0de;
    const PLACED: u32 = 0x7654_3210;
    // The fresh process retains this 128-KiB fixture until exit. Only
    // the first half is registered; the placed source is CPU-owned.
    let memory = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            2 * LEN,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    }
    .cast::<u8>();
    assert!(!memory.is_null());
    let base = memory as usize;
    let at = base + 4096;
    let src = base + LEN;
    unsafe {
        (at as *mut u32).write(INITIAL_A);
        ((at + 4) as *mut u32).write(INITIAL_B);
        (src as *mut u32).write(PLACED);
    }
    crate::shadow::register(0xf111, base as u64, LEN as u64);
    let first = crate::shadow::find(at as u64, 8).unwrap();
    assert!(!first.in_place() && !first.carded());
    let a = host.new_list().unwrap();
    let (upload, data) = host.upload_buffer(256).unwrap();
    unsafe { data.cast::<u32>().write(FLIGHT) };
    a.keep(&upload);
    first.refresh(&a, at as u64, 8);
    first.gpu_writes(&a, at as u64, 4);
    unsafe {
        a.list.ResourceBarrier(&[transition(
            &first.buffer,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        a.list
            .CopyBufferRegion(&first.buffer, first.offset(at as u64), &upload, 0, 4);
        a.list.ResourceBarrier(&[transition(
            &first.buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }
    a.close();
    let destination = if alias {
        crate::shadow::register(0xf222, at as u64, 256);
        crate::shadow::find((at + 4) as u64, 4).unwrap()
    } else {
        first.clone()
    };
    assert_eq!(Arc::ptr_eq(&first, &destination), !alias);
    let b = host.new_list().unwrap();
    let (filled, filled_data) = b.upload(host, LEN as u64).unwrap();
    b.defer_fill_buffer(&filled, filled_data, at as *const u8, 8);
    unsafe {
        b.list.ResourceBarrier(&[transition(
            &destination.buffer,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
    }
    assert!(b.place_copy(at + 4, src, 4));
    // Exercise the exact refresh side effect the same-Shadow guard
    // relies on; its pending placed-write bytes must stay protected.
    destination.refresh(&b, (at + 4) as u64, 4);
    let (output, output_data) = host.shared_buffer(LEN as u64).unwrap();
    b.keep(&output);
    unsafe {
        std::ptr::write_bytes(output_data, 0xee, 12);
        b.list.ResourceBarrier(&[
            transition(
                &destination.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ]);
        b.list.CopyBufferRegion(&output, 0, &filled, 0, 8);
        b.list.CopyBufferRegion(
            &output,
            8,
            &destination.buffer,
            destination.offset((at + 4) as u64),
            4,
        );
        b.list.ResourceBarrier(&[
            transition(
                &filled,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            transition(
                &destination.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            transition(
                &output,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ]);
    }
    b.close();
    let before = FRONT_FILLS.each_ref().map(|n| n.load(Ordering::Relaxed));
    let enabled = front_fills();
    let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    // Release after the intended admission/refusal is observed, or after
    // a bounded watchdog interval if it never occurs. No large busy GPU
    // workload is needed just to retain the first flight.
    let release = gate.clone();
    let watched = if alias { 2 } else { 1 };
    let releaser = std::thread::spawn(move || {
        let began = std::time::Instant::now();
        let limit = std::time::Duration::from_millis(if enabled { 2000 } else { 100 });
        while began.elapsed() < limit
            && (!enabled || FRONT_FILLS[watched].load(Ordering::Relaxed) == before[watched])
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let saw = enabled && FRONT_FILLS[watched].load(Ordering::Relaxed) > before[watched];
        // SAFETY: this fence belongs only to this test queue's gate.
        unsafe { release.Signal(1) }.unwrap();
        saw
    });
    unsafe { host.queue.Wait(&gate, 1) }.unwrap();
    let first_number = host.execute_own(&a);
    let second_number = host.execute_own(&b);
    let saw = releaser.join().unwrap();
    settle_now(WHY_SYNC);
    assert!(first_number > 0 && second_number > first_number);
    assert!(FINISHED.load(Ordering::Acquire) >= second_number);
    // SAFETY: the production relay completed the native fence and
    // landing before this mapped output is inspected.
    let observed = unsafe { std::slice::from_raw_parts(output_data.cast::<u32>(), 3) };
    assert_eq!(observed, &[FLIGHT, INITIAL_B, PLACED]);
    assert_eq!(
        saw, enabled,
        "the native fixture must exercise the selected path, not merely produce matching bytes"
    );
    let after = FRONT_FILLS.each_ref().map(|n| n.load(Ordering::Relaxed));
    assert_eq!(after[1] - before[1], u64::from(enabled && !alias));
    assert_eq!(after[2] - before[2], u64::from(alias));
    eprintln!(
        "placed front-fill WARP: enabled={enabled} alias={alias} recorded={} alias_refused={} values={observed:x?}",
        after[1] - before[1],
        after[2] - before[2]
    );
}

#[test]
#[cfg(feature = "diagnostics")]
#[ignore = "fresh WARP process with relay2/card_steps2/window4096; front-fill opt-in may be 0 (control) or 1"]
fn warp_front_fill_preserves_the_value_before_a_placed_copy() {
    front_fill_readback(false);
}

#[test]
#[cfg(feature = "diagnostics")]
#[ignore = "fresh WARP process with relay2/card_steps2/window4096 and front-fill opt-in1"]
fn warp_front_fill_refuses_a_distinct_shadow_destination() {
    front_fill_readback(true);
}

fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
    Does::Copy {
        dst,
        src,
        len,
        asked,
    }
}

fn fill(src: usize, len: usize, asked: bool) -> Does {
    Does::Fill {
        src,
        len,
        asked,
        to: true,
    }
}

fn stuck(src: usize, len: usize) -> Does {
    Does::Fill {
        src,
        len,
        asked: false,
        to: false,
    }
}

/// What is done on the card, as (place, level), in stage 2.
fn planned(does: &[Does]) -> Vec<(usize, u32)> {
    plan(does, 2, true, &mut None).unwrap()
}

/// Only what is asked for is taken, all of it, and a step that stands
/// in none of their ways stays where it is.
#[test]
fn steps_apart_from_one_another_are_taken() {
    let does = [
        copy(1000, 5000, 100, false),
        fill(2000, 64, true),
        Does::Refresh {
            shadow: 1,
            from: 0,
            to: 9000,
        },
        copy(3000, 6000, 100, true),
        fill(1000, 64, false),
        Does::Read {
            from: 3100,
            to: 4000,
            asked: false,
        },
        stuck(3100, 5),
    ];
    assert_eq!(planned(&does), [(1, 0), (3, 0)]);
    // Two fills of the same bytes.
    assert_eq!(
        plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None),
        Ok(vec![(0, 0), (1, 0)])
    );
    assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
    // Ends that touch are apart.
    let does = [
        copy(1000, 5000, 100, true),
        copy(900, 9000, 100, false),
        copy(1100, 9000, 5, false),
        copy(4900, 9000, 100, false),
    ];
    assert_eq!(planned(&does), [(0, 0)]);
}

/// What depends on a taken step, or it on it, is taken too, on the level
/// the order of the steps asks for.
#[test]
fn steps_that_depend_on_one_another_are_taken_in_order() {
    let taken = copy(1000, 5000, 100, true);
    // Reads what it writes, behind and ahead of it.
    assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
    assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
    assert_eq!(
        planned(&[taken, copy(7000, 1050, 10, false)]),
        [(0, 0), (1, 1)]
    );
    // Writes what it reads, and what it writes.
    assert_eq!(
        planned(&[copy(5099, 9000, 1, false), taken]),
        [(0, 0), (1, 1)]
    );
    assert_eq!(
        planned(&[taken, copy(5099, 9000, 1, false)]),
        [(0, 0), (1, 1)]
    );
    assert_eq!(
        planned(&[taken, copy(999, 9000, 2, false)]),
        [(0, 0), (1, 1)]
    );
    // The same list twice.
    assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
    // A chain, with steps apart from it in between, and two fills of one
    // copy on one level.
    let does = [
        copy(8000, 7000, 50, false),
        taken,
        copy(2000, 1010, 20, false),
        fill(90_000, 10, false),
        fill(2000, 20, false),
        fill(2010, 20, true),
        copy(1000, 2005, 5, false),
        fill(1000, 100, false),
    ];
    assert_eq!(
        planned(&does),
        [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]
    );
    // A fill is in nobody's way.
    assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
    // A copy ahead that a taken one only shares its source with.
    assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
}

/// A copy at its place in a list is in the way of what reads or writes its
/// bytes behind it, not of what did ahead of it.
#[test]
fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
    let placed = Does::Placed {
        dst: 2000,
        src: 3000,
        len: 64,
    };
    let behind = |does: &[Does]| {
        let mut found = None;
        let refused = plan(does, 2, true, &mut found);
        assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
        assert_eq!(
            plan(does, 2, false, &mut None).is_err(),
            does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }])
        );
        found
    };
    assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
    assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
    assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
    assert_eq!(
        behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]),
        Some((1, 2))
    );
    // One that writes what it copies from, and one that writes over it.
    assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
    assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
    assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
    assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));
}

/// Whatever the steps, done level by level (in a level every read
/// before every write) they read and leave what they read and leave one
/// after the other, the CPU's steps ahead of all of them.
#[test]
fn levels_do_what_the_order_does() {
    let mut seed = 12345u32;
    let mut random = move |n: u32| {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        (seed >> 16) % n
    };
    let (mut done, mut refused) = (0, 0);
    for _ in 0..4000 {
        let does: Vec<Does> = (0..2 + random(9))
            .map(|_| {
                let (at, other, len) = (
                    random(60) as usize,
                    random(60) as usize,
                    1 + random(8) as usize,
                );
                let asked = random(4) == 0;
                match random(8) {
                    0..4 => copy(at, other, len, asked),
                    4..6 => fill(at, len, asked),
                    6 => stuck(at, len),
                    _ => Does::Read {
                        from: at,
                        to: at + len,
                        asked: false,
                    },
                }
            })
            .collect();
        let Ok(chosen) = plan(&does, 2, true, &mut None) else {
            refused += 1;
            continue;
        };
        done += 1;
        let start: Vec<u32> = (0..80).collect();
        // One after the other: what each reads, and what is left.
        let mut memory = start.clone();
        let mut wanted = Vec::new();
        for d in &does {
            let (from, to) = match *d {
                Does::Read { from, to, .. } => (from, to),
                _ => reads_writes(d).unwrap().0,
            };
            wanted.push(memory[from..to].to_vec());
            if let Does::Copy { dst, src, len, .. } = *d {
                memory.copy_within(src..src + len, dst);
            }
        }
        // The CPU's, then the card's.
        let mut cpu = start.clone();
        let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
        for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
            let (from, to) = match *d {
                Does::Read { from, to, .. } => (from, to),
                _ => reads_writes(d).unwrap().0,
            };
            assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
            if let Does::Copy { dst, src, len, .. } = *d {
                cpu.copy_within(src..src + len, dst);
            }
        }
        let mut card = cpu.clone();
        for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
            let of: Vec<usize> = chosen
                .iter()
                .filter(|c| c.1 == level)
                .map(|c| c.0)
                .collect();
            let before = card.clone();
            for i in of {
                let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                assert_eq!(
                    before[from..to],
                    wanted[i][..],
                    "step {i} of {does:?}: {chosen:?}"
                );
                if matches!(does[i], Does::Copy { .. }) {
                    card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                }
            }
        }
        assert_eq!(card, memory, "{does:?}: {chosen:?}");
    }
    assert!(done > 500 && refused > 100, "{done} {refused}");
}

/// What cannot be done on the card refuses the lot, where it stands in
/// the way.
#[test]
fn steps_in_the_way_are_refused() {
    let taken = copy(1000, 5000, 100, true);
    assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
    // A texture that itself waits for flights; a fill that cannot be
    // taken but waits.
    assert!(
        plan(
            &[
                taken,
                Does::Read {
                    from: 1,
                    to: 2,
                    asked: true
                }
            ],
            2,
            true,
            &mut None
        )
        .is_err()
    );
    assert!(
        plan(
            &[Does::Fill {
                src: 1,
                len: 1,
                asked: true,
                to: false
            }],
            2,
            true,
            &mut None
        )
        .is_err()
    );
    // Reads on the CPU of what it writes: behind it, not ahead of it.
    for read in [
        Does::Read {
            from: 900,
            to: 1001,
            asked: false,
        },
        stuck(1050, 3),
    ] {
        assert!(
            plan(&[taken, read], 2, true, &mut None).is_err(),
            "{read:?} behind"
        );
        assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
    }
    // Also of what is taken along.
    assert!(
        plan(
            &[taken, copy(3000, 1000, 10, false), stuck(3005, 1)],
            2,
            true,
            &mut None
        )
        .is_err()
    );
    // Into itself, and copies without stage 2.
    assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
    assert!(plan(&[taken], 1, true, &mut None).is_err());
    assert!(
        plan(
            &[fill(1000, 4, true), copy(1000, 5000, 100, false)],
            1,
            true,
            &mut None
        )
        .is_err()
    );
}

#[test]
fn a_refresh_of_another_host_copy_is_seen() {
    let does = [Does::Refresh {
        shadow: 7,
        from: 100,
        to: 200,
    }];
    assert!(!elsewhere(&does, 7, 100, 200));
    assert!(elsewhere(&does, 8, 199, 300));
    assert!(!elsewhere(&does, 8, 200, 300));
}

/// A value written behind a flight, or a read-back, is in no host copy
/// before it lands.
#[test]
fn what_no_host_copy_holds_is_refused() {
    let writers = [Writer {
        shadow: None,
        from: 100,
        to: 108,
        copy: false,
    }];
    assert!(holder(&writers, 104, 120).is_err());
}

/// Reads are all before writes, between two buffers and within one, and
/// the buffers are usable in the lists that follow in the same call.
#[test]
fn the_card_copies_what_is_recorded() {
    let Some(host) = host() else {
        return; // no host GPU
    };
    let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
    let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
    // SAFETY: mappings of 64 KiB.
    let (a_bytes, b_bytes) = unsafe {
        (
            std::slice::from_raw_parts_mut(a_data, 1 << 16),
            std::slice::from_raw_parts_mut(b_data, 1 << 16),
        )
    };
    for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
        (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
    }
    let was = a_bytes.to_vec();
    let own = host.own_list(true).unwrap();
    // Within `a` (there and back), from `a` to `b`, and a read alone.
    record(
        true,
        &own.list.list,
        own.between.as_ref().unwrap(),
        &[
            (&a, 33, 0, 100),
            (&a, 2000, 256, 100),
            (&a, 5001, 512, 7),
            (&a, 9, 1024, 4),
            (&a, 7000, 3072, 32),
            (&a, 7032, 3104, 32),
        ],
        &[
            (&a, 2000, 0, 100),
            (&a, 33, 256, 100),
            (&b, 77, 512, 7),
            (&b, 20000, 3072, 32),
            (&b, 20032, 3104, 32),
        ],
    );
    // A level behind it, of what it wrote.
    record(
        false,
        &own.list.list,
        own.between.as_ref().unwrap(),
        &[(&b, 77, 2048, 7)],
        &[(&b, 1077, 2048, 7)],
    );
    own.list.close();
    // A list behind it that uses the buffers in other ways.
    let next = host.new_list().unwrap();
    let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
    // SAFETY: an open list; live buffers.
    unsafe {
        next.list
            .CopyBufferRegion(&out, 0, own.between.as_ref().unwrap(), 1024, 4);
        next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
    }
    next.close();
    host.execute(&[&own.list, &next]);
    // With the debug layer (`SCARLETT_D3D12_DEBUG=1`, diagnostics).
    assert_eq!(host.log_messages(), None);
    assert_eq!(a_bytes[2000..2100], was[33..133]);
    assert_eq!(a_bytes[33..133], was[2000..2100]);
    assert_eq!(b_bytes[77..84], was[5001..5008]);
    assert_eq!(b_bytes[1077..1084], was[5001..5008]);
    assert_eq!(b_bytes[20000..20064], was[7000..7064]);
    assert_eq!((b_bytes[19999], b_bytes[20064]), (0xee, 0xee));
    assert_eq!(b_bytes[4096..4196], was[2000..2100]);
    // SAFETY: a mapping of 64 KiB.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(out_data, 4) },
        &was[9..13]
    );
    assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
    a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
    a_bytes[33..133].copy_from_slice(&was[33..133]);
    assert_eq!(a_bytes, &was[..]);
    // As the landing does: its next use records anew.
    POOL.lock().unwrap().push(own);
    let own = host.own_list(true).unwrap();
    own.list.close();
}

/// The whole way, in a process of its own with the relay on:
/// `SCARLETT_RELAY=2 SCARLETT_CARD_STEPS=2 cargo test -p scarlett-gpu --lib
/// card_steps -- --ignored --test-threads=1`. A flight's list writes
/// part of what the next submission's copy reads, the title wrote the
/// rest; the copy is done on the card behind the flight, and a second
/// one reads what the first wrote. Title memory ends as on the CPU.
#[test]
#[ignore = "wants SCARLETT_RELAY=2 SCARLETT_CARD_STEPS=2 and a process of its own"]
fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    const LEN: usize = 4 << 20;
    // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
    // under a flight's writes: the flights that declared them are waited
    // for.
    let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() {
        0
    } else {
        0x20_0000
    };
    let Some(host) = host() else {
        return;
    };
    assert!(
        relay_exact() && stage() == 2,
        "set SCARLETT_RELAY=2 SCARLETT_CARD_STEPS=2"
    );
    // Two title buffers: in the first a copy within it, from it into the
    // second, and back.
    let (title, start) = {
        // SAFETY: memory of our own, never freed.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT | write_watch,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!base.is_null());
        // SAFETY: `LEN` bytes just committed.
        (
            unsafe { std::slice::from_raw_parts_mut(base, LEN) },
            base as usize,
        )
    };
    const HALF: usize = LEN / 2;
    crate::shadow::register(0x1111, start as u64, HALF as u64);
    crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
    let first = crate::shadow::find(start as u64, 64).unwrap();
    let (slow_from, slow_to) = (
        host.uav_buffer(64 << 20).unwrap(),
        host.uav_buffer(64 << 20).unwrap(),
    );
    let before = DONE[1].load(Ordering::Relaxed);
    let mut lists = Vec::new();
    for round in 0..8usize {
        // The title writes; then a "shader" of a flight writes 300 bytes
        // of what the copy reads, behind some work.
        let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
        for (i, b) in title[4000..6000].iter_mut().enumerate() {
            *b = seed(i);
        }
        let (upload, data) = host.upload_buffer(4096).unwrap();
        for i in 0..300 {
            // SAFETY: inside the mapping.
            unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
        }
        let a = host.new_list().unwrap();
        first.refresh(&a, start as u64, HALF as u64);
        first.gpu_writes(&a, start as u64, HALF as u64);
        // SAFETY: an open list; live buffers.
        unsafe {
            for _ in 0..24 {
                a.list
                    .CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
            }
            a.list
                .CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
            a.list.ResourceBarrier(&[transition(
                &first.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        a.close();
        host.execute_own(&a);
        // With the flight in the air, beside what it writes.
        for (i, b) in title[5300..5400].iter_mut().enumerate() {
            *b = seed(1300 + i) ^ 0x5c;
        }
        // Thousands of runs of bytes of its own.
        for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
            *b = 1 + round as u8;
        }
        // Into the second buffer, and within the first.
        let b = host.new_list().unwrap();
        b.defer_copy(
            (start + HALF + 100) as *mut u8,
            (start + 4001) as *const u8,
            1500,
        );
        b.defer_copy(
            (start + 900_001) as *mut u8,
            (start + 4400) as *const u8,
            777,
        );
        b.defer_copy(
            (start + HALF + 10_000) as *mut u8,
            (start + 1_700_000) as *const u8,
            8000,
        );
        // What depends on them: a copy of the first copy, upload memory
        // filled from that, and the first one's bytes copied over.
        b.defer_copy(
            (start + 1_500_000) as *mut u8,
            (start + HALF + 600) as *const u8,
            700,
        );
        let (staging, staged) = b.upload(host, 4096).unwrap();
        b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
        b.defer_copy(
            (start + HALF + 300) as *mut u8,
            (start + 8000) as *const u8,
            64,
        );
        b.close();
        host.execute_own(&b);
        // What the first wrote, read by the next submission.
        let c = host.new_list().unwrap();
        c.defer_copy(
            (start + 1_200_000) as *mut u8,
            (start + HALF + 100) as *const u8,
            1500,
        );
        c.close();
        let number = host.execute_own(&c);
        settle_now(WHY_SYNC);
        assert!(FINISHED.load(Ordering::Acquire) >= number);
        let wanted: Vec<u8> = (0..2000)
            .map(|i| match i {
                500..800 => 0x80 | (round * 31 + i - 500) as u8,
                1300..1400 => seed(i) ^ 0x5c,
                _ => seed(i),
            })
            .collect();
        assert!(
            title[4000..6000] == wanted[..],
            "what the flight wrote, round {round}"
        );
        // (The copy over the first one's bytes came last.)
        let mut over = wanted[1..1501].to_vec();
        over[200..264].fill(0);
        assert!(
            title[HALF + 100..HALF + 1600] == over[..],
            "the copy to the other buffer, round {round}"
        );
        assert!(
            title[1_500_000..1_500_700] == wanted[501..1201],
            "the copy behind a copy, round {round}"
        );
        // SAFETY: the mapping, which the flight wrote and has landed.
        let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
        assert!(
            staged == &wanted[601..1101],
            "the fill behind it, round {round}"
        );
        assert!(
            title[900_001..900_778] == wanted[400..1177],
            "the copy within the buffer, round {round}"
        );
        assert!(
            title[1_200_000..1_201_500] == over[..],
            "the copy of the copy, round {round}"
        );
        assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
        assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
        assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
        let runs = &title[HALF + 10_000..HALF + 18_000];
        assert!(
            runs.chunks(2).all(|b| b == [1 + round as u8, 0]),
            "the runs, round {round}"
        );
        a.keep(&upload);
        lists.extend([a, b, c]);
    }
    assert_eq!(host.log_messages(), None);
    let done = DONE[1].load(Ordering::Relaxed) - before;
    eprintln!(
        "{done} of 48 copies were done on the card, {} submissions waited",
        DONE[3].load(Ordering::Relaxed)
    );
    eprintln!(
        "settles for title memory under shader writes: {}",
        LATE_STATS[WHY_STALE].load(Ordering::Relaxed)
    );
    assert!(done >= 20, "only {done} copies were done on the card");
}
