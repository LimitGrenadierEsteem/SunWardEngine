//! Exact GFX10 wave64 primitives in a group containing two logical waves.
//! Hardware fixtures are explicit gates: missing NVIDIA hardware, DXIL
//! validation, pipeline creation or execution fails instead of skipping.
use super::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

const S_BARRIER: u32 = 0xBF8A_0000;

const fn sop1(op: u8, dst: u8, src: u8) -> u32 {
    0xBE80_0000 | (dst as u32) << 16 | (op as u32) << 8 | src as u32
}
const fn sop2(op: u8, dst: u8, a: u8, b: u8) -> u32 {
    0x8000_0000 | (op as u32) << 23 | (dst as u32) << 16 | (b as u32) << 8 | a as u32
}
const fn vop1(op: u16, dst: u8, src: u16) -> u32 {
    0x7E00_0000 | (dst as u32) << 17 | (op as u32) << 9 | src as u32
}
const fn vop2(op: u8, dst: u8, a: u16, b: u8) -> u32 {
    (op as u32) << 25 | (dst as u32) << 17 | (b as u32) << 9 | a as u32
}
const fn vop3(op: u16, dst: u8, a: u16, b: u16, c: u16) -> [u32; 2] {
    [
        0xD400_0000 | (op as u32) << 16 | dst as u32,
        a as u32 | (b as u32) << 9 | (c as u32) << 18,
    ]
}
const fn vgpr(index: u8) -> u16 {
    256 + index as u16
}
const fn ds(op: u8, dst: u8, address: u8, value: u8) -> [u32; 2] {
    [
        0xD800_0000 | (op as u32) << 18,
        (dst as u32) << 24 | (value as u32) << 8 | address as u32,
    ]
}
const fn store(value: u8, address: u8, offset: u16) -> [u32; 2] {
    [
        0xE070_1000 | offset as u32,
        0x8002_0000 | (value as u32) << 8 | address as u32,
    ]
}
fn branch(op: u32, at: usize, target: usize) -> u32 {
    let relative =
        i16::try_from(target as isize - at as isize - 1).expect("short synthetic branch");
    op | u32::from(relative as u16)
}

fn with_policy<T>(pair_sync: bool, run: impl FnOnce() -> T) -> T {
    struct Restore {
        wave: Option<u32>,
        paired: Option<bool>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            lower::TEST_HOST_WAVE.set(self.wave);
            lower::TEST_WAVE64_PAIR_SYNC.set(self.paired);
        }
    }
    let _restore = Restore {
        wave: lower::TEST_HOST_WAVE.replace(Some(32)),
        paired: lower::TEST_WAVE64_PAIR_SYNC.replace(Some(pair_sync)),
    };
    run()
}

fn with_loop_limit<T>(limit: u32, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            super::super::translation_policy::TEST_LOOP_LIMIT.set(self.0);
        }
    }
    let _restore = Restore(super::super::translation_policy::TEST_LOOP_LIMIT.replace(Some(limit)));
    run()
}

fn native_with_lds(body: &[u32], threads: u32) -> NativeProgram {
    let mut native = native_of(body, true, threads);
    let lds_blocks = threads.saturating_mul(4).div_ceil(512).max(1);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: (5 << 1) | (lds_blocks << 15), // s0..s4 and enough LDS for every thread
        threads: [threads, 1, 1],
    });
    native
}

/// Synthetic programs exercise public emit's exact recovery, while the
/// captured fixture separately exercises public translate on real bytes.
fn emitted(native: &NativeProgram) -> HostShader {
    with_policy(true, || {
        assert!(lower::paired_wave64(native));
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("synthetic GFX10 ISA");
        let st = structure::structure(&p).expect("synthetic structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("synthetic resources");
        let io = io::raise(&p, native).expect("synthetic compute I/O");
        let bytes = crate::dxbc::build(&[]);
        let container = crate::dxbc::Container::parse(&bytes).expect("empty synthetic container");
        super::super::emit(&container, native, &p, &st, &io, &res)
            .expect("public emit must lower exact wave64 operations through pair rendezvous")
    })
}

fn validated(mut shader: HostShader) -> HostShader {
    let path = validator::Validator::default_path();
    let mut validator = validator::Validator::load(path.as_deref())
        .unwrap_or_else(|error| panic!("required DXIL validator {path:?}: {error}"));
    validator
        .validate(&mut shader.dxil)
        .expect("pair-sync DXIL must validate");
    shader
}

fn nvidia_wave32() -> Host {
    let host =
        Host::new(false).expect("pair-sync acceptance requires actual NVIDIA SM6.6 hardware");
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: live device and correctly sized native query structures.
    let adapter = unsafe {
        let factory: IDXGIFactory4 =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI factory");
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .expect("actual native adapter");
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                std::mem::size_of_val(&waves) as u32,
            )
            .expect("native wave capabilities");
        adapter.GetDesc1().expect("actual adapter description")
    };
    let end = adapter
        .Description
        .iter()
        .position(|&word| word == 0)
        .unwrap_or(adapter.Description.len());
    let name = String::from_utf16_lossy(&adapter.Description[..end]);
    eprintln!(
        "WAVE64_PAIR_ADAPTER: name={name:?} vendor_id={:#06x} device_id={:#06x} min_wave={} max_wave={}",
        adapter.VendorId, adapter.DeviceId, waves.WaveLaneCountMin, waves.WaveLaneCountMax
    );
    assert_eq!(
        adapter.VendorId, 0x10de,
        "NVIDIA is required; another adapter does not satisfy this gate"
    );
    assert_eq!(adapter.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    assert!(waves.WaveOps.as_bool());
    assert_eq!((waves.WaveLaneCountMin, waves.WaveLaneCountMax), (32, 32));
    host
}

fn dispatch(
    host: &Host,
    shader: &HostShader,
    root: &ID3D12RootSignature,
    pipeline: &ID3D12PipelineState,
    constants: [u32; 4],
    words: u32,
) -> Vec<u32> {
    let mut data = vec![0; shader.user_data_dwords().max(1) as usize];
    for user in &shader.user_data {
        data[user.index as usize] = match (user.root, user.slot) {
            (RootType::Constants, 0) => constants[user.dword as usize],
            (RootType::Table, 1) => 0,
            other => panic!("unexpected synthetic binding {other:?}"),
        };
    }
    let output = host
        .dispatch(
            root,
            pipeline,
            &Dispatch {
                roots: vec![(0, Root::Constants(data))],
                views: &[View::RawUav(words)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("native pair-sync dispatch must complete");
    assert_eq!(output.len(), 1);
    assert!(output[0].len() >= words as usize);
    output.into_iter().next().unwrap()
}

/// Each logical wave chooses its own 64-bit EXEC from s0:s1 or s2:s3.
/// Every lane records popcount, low/full rank, readlane(63), first active
/// lane and a masked LDS read. The inactive LDS address is deliberately
/// outside the allocation; widened execution must guard it before GEP.
fn mask_program(threads: u32) -> NativeProgram {
    let mut words = vec![
        vop2(0x16, 1, 128 + 6, 0), // v1 = thread / 64
        vop1(2, 6, vgpr(1)),       // s6 = logical wave
        0xBF06_8006,               // s_cmp_eq_u32 s6, 0
        sop2(0x0b, 12, 0, 2),      // s12:s13 = selected mask
        vop2(0x1a, 9, 128 + 2, 0), // v9 = thread * 4
    ];
    words.extend(ds(0x0d, 0, 9, 0)); // LDS[thread] = thread
    words.extend([
        S_BARRIER, // native whole-group phase boundary
        vop1(1, 11, 255),
        0xffff_fffc, // invalid inactive LDS address
    ]);
    words.extend(vop3(0x101, 10, vgpr(11), vgpr(9), 12)); // v10 = mask ? v9 : invalid
    words.extend([
        vop1(1, 2, 193),
        vop1(1, 3, 193),    // rank sentinels (-1)
        sop1(3, 16, 128),   // empty logical wave keeps first-lane result zero
        sop1(0x24, 14, 12), // save EXEC; EXEC &= selected mask
        sop1(0x10, 7, 126), // s7 = s_bcnt1_i32_b64 EXEC
    ]);
    let skip = words.len();
    words.push(0); // s_cbranch_execz to EXEC restoration
    words.extend(vop3(0x365, 2, 126, 128, 0)); // v_mbcnt_lo v2, exec_lo, 0
    words.push(vop1(1, 3, vgpr(2))); // preserve low-half rank
    words.extend(vop3(0x366, 2, 127, vgpr(2), 0)); // v_mbcnt_hi v2, exec_hi, v2
    words.push(vop1(2, 16, vgpr(0))); // readfirstlane s16, thread
    words.extend(ds(0x36, 12, 10, 0)); // masked LDS read
    let restore = words.len();
    words[skip] = branch(0xBF88_0000, skip, restore);
    words.extend([
        sop1(4, 126, 14), // restore whole logical EXEC
        S_BARRIER,
    ]);
    words.extend(vop3(0x360, 17, vgpr(0), 128 + 63, 0)); // readlane after restore, also for an empty wave
    words.extend([
        vop1(1, 4, 7),
        vop1(1, 5, 16),
        vop1(1, 6, 17),
        vop1(1, 7, 12),            // selected mask low bits
        vop2(0x1a, 9, 128 + 5, 0), // eight output words per thread
    ]);
    for (field, value) in [0, 4, 3, 2, 6, 5, 12, 7].into_iter().enumerate() {
        words.extend(store(value, 9, (field * 4) as u16));
    }
    native_with_lds(&words, threads)
}

const fn low_mask(lanes: u32) -> u64 {
    if lanes == 64 {
        u64::MAX
    } else {
        (1u64 << lanes) - 1
    }
}

#[test]
#[ignore = "explicit NVIDIA wave32 pair-sync hardware acceptance"]
fn two_logical_waves_keep_exact_64_lane_masks_ranks_and_reads() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = nvidia_wave32();
    let shader = validated(emitted(&mask_program(128)));
    let (root, pipeline) = host
        .compute_pipeline(&shader)
        .expect("NVIDIA must accept exact pair-sync primitive PSO");
    let cases = [
        ("empty/full", [0, u64::MAX]),
        ("full/empty", [u64::MAX, 0]),
        ("31/33", [low_mask(31), low_mask(33)]),
        ("32/63", [low_mask(32), low_mask(63)]),
        ("33/31", [low_mask(33), low_mask(31)]),
        ("upper/lower", [u64::MAX << 32, low_mask(32)]),
        ("last/first", [1u64 << 63, 1]),
        (
            "alternating",
            [0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555],
        ),
        ("64/64", [u64::MAX, u64::MAX]),
    ];
    for (label, masks) in cases {
        let constants = [
            masks[0] as u32,
            (masks[0] >> 32) as u32,
            masks[1] as u32,
            (masks[1] >> 32) as u32,
        ];
        let output = dispatch(&host, &shader, &root, &pipeline, constants, 128 * 8);
        for thread in 0..128u32 {
            let wave = thread / 64;
            let lane = thread % 64;
            let mask = masks[wave as usize];
            let got = &output[thread as usize * 8..thread as usize * 8 + 8];
            assert_eq!(got[0], thread, "{label}: native thread identity");
            assert_eq!(
                got[1],
                mask.count_ones(),
                "{label}: wave {wave}, lane {lane}, exact 64-bit popcount"
            );
            assert_eq!(
                got[4],
                wave * 64 + 63,
                "{label}: wave {wave}, lane {lane}, readlane(63)"
            );
            assert_eq!(got[7], mask as u32, "{label}: selected logical-wave mask");
            if mask != 0 {
                assert_eq!(
                    got[5],
                    wave * 64 + mask.trailing_zeros(),
                    "{label}: wave {wave}, first active lane"
                );
            } else {
                assert_eq!(
                    got[5], 0,
                    "{label}: empty logical wave skips the masked first-lane operation"
                );
            }
            if mask & (1u64 << lane) != 0 {
                let low_rank = (mask & low_mask(lane.min(32)) & u64::from(u32::MAX)).count_ones();
                let rank = (mask & low_mask(lane)).count_ones();
                assert_eq!(
                    got[2], low_rank,
                    "{label}: wave {wave}, lane {lane}, mbcnt_lo"
                );
                assert_eq!(
                    got[3], rank,
                    "{label}: wave {wave}, lane {lane}, mbcnt_lo+hi"
                );
                assert_eq!(got[6], thread, "{label}: active LDS address");
            }
        }
    }
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("device remains valid after mask/LDS cases");
    eprintln!(
        "WAVE64_PAIR_MASKS_PASS: group128=true logical_waves=2 cases={} popcount64=true rank_lo_hi=true readlane63=true readfirstlane=true empty_wave=true inactive_lds_bounds=true",
        cases.len()
    );
}

/// s0/s1 specify independent trip counts, s2/s3 independent active prefixes.
/// A whole logical wave can finish while its neighbour keeps rendezvousing.
/// Native s_barrier then makes the final LDS values visible across waves.
/// The rotated shape skips a linear EXEC prefix on its first entry, then
/// its conditional latch returns through that prefix on later iterations.
fn loop_program(rotated: bool) -> NativeProgram {
    let mut words = vec![
        vop2(0x16, 1, 128 + 6, 0),
        vop1(2, 6, vgpr(1)),
        0xBF06_8006,
        sop2(0x0a, 12, 0, 1), // this wave's trip count
        0xBF06_8006,
        sop2(0x0a, 13, 2, 3), // this wave's active lane count
        sop1(3, 15, 128),
        sop1(3, 16, 128),           // rounds=0, sum=0
        vop2(0x1b, 2, 128 + 63, 0), // local lane = thread & 63
        vop2(0x1a, 4, 128 + 2, 0),
        vop1(1, 5, 128),
    ];
    words.extend(ds(0x0d, 0, 4, 5)); // LDS initialized before either loop
    words.push(S_BARRIER);
    words.push(0xBF0A_0C0F); // s_cmp_lt_u32 rounds, limit
    let exit = words.len();
    words.push(0); // s_cbranch_scc0 exit
    let enter = rotated.then(|| {
        let at = words.len();
        words.push(0); // first entry skips the iteration prefix
        at
    });
    let prefix = words.len();
    if rotated {
        words.push(sop2(0x0f, 126, 126, 18)); // s_and_b64 exec, exec, restored s[18:19]
    }
    let body = words.len();
    if let Some(enter) = enter {
        words[enter] = branch(0xBF82_0000, enter, body);
    }
    words.extend([
        0x7D88_040D,         // v_cmp_gt_u32 vcc, s13, local_lane
        sop1(0x24, 18, 106), // save EXEC; active prefix
        sop1(0x10, 7, 126),  // exact active count, including zero
    ]);
    words.extend(vop3(0x360, 17, vgpr(0), 128 + 63, 0));
    words.extend([
        sop1(4, 126, 18),     // restore every lane of this logical wave
        sop2(0, 16, 16, 7),   // sum += popcount
        sop2(0, 16, 16, 17),  // sum += readlane(thread, 63)
        sop2(0, 15, 15, 129), // ++rounds
        0xBF0A_0C0F,          // s_cmp_lt_u32 rounds, limit
    ]);
    let back = words.len();
    words.push(branch(
        0xBF85_0000,
        back,
        if rotated { prefix } else { body },
    ));
    let done = words.len();
    words[exit] = branch(0xBF84_0000, exit, done);
    words.push(vop1(1, 5, 16));
    words.extend(ds(0x0d, 0, 4, 5)); // final own-wave sum for every lane
    words.push(S_BARRIER); // must remain whole-group synchronization
    words.extend([
        vop2(0x1d, 6, 128 + 64, 0), // partner logical wave, same lane
        vop2(0x1a, 6, 128 + 2, 6),
    ]);
    words.extend(ds(0x36, 7, 6, 0)); // partner's final sum
    words.extend([vop1(1, 6, 15), vop2(0x1a, 9, 128 + 4, 0)]);
    for (field, value) in [0, 5, 7, 6].into_iter().enumerate() {
        words.extend(store(value, 9, (field * 4) as u16));
    }
    native_with_lds(&words, 128)
}

#[test]
#[ignore = "explicit NVIDIA wave32 pair-sync hardware acceptance"]
fn logical_waves_finish_different_loops_and_keep_native_group_barriers() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = nvidia_wave32();
    let cases = [
        [0, 3, 64, 33],
        [5, 1, 31, 64],
        [1, 7, 32, 63],
        [7, 2, 33, 0],
        [3, 9, 63, 31],
    ];
    for rotated in [false, true] {
        let native = loop_program(rotated);
        if rotated {
            // Prove the fixture keeps the problematic CFG shape: a plain
            // Jump from the scalar/mask prefix to an earlier RPO header.
            let p =
                ir::build(&native.code, native.wave64, native.vgprs).expect("rotated fixture ISA");
            let order = ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (position, &block) in order.iter().enumerate() {
                place[block] = position;
            }
            assert!(p.blocks.iter().enumerate().any(|(block, data)| {
                data.insts.iter().any(|inst| inst.name() == "s_and_b64")
                    && matches!(data.exit, ir::Exit::Jump(header) if place[header] <= place[block])
            }), "rotated fixture must contain the plain-Jump RPO backedge");
        }
        // Both limits are local to this translation thread. At limit 3,
        // normal loop exit must still execute the native group barrier and
        // cross-wave LDS exchange; no environment variable is mutated.
        for limit in [32, 3] {
            let shader = validated(with_loop_limit(limit, || emitted(&native)));
            let (root, pipeline) = host
                .compute_pipeline(&shader)
                .expect("NVIDIA must accept simple and rotated logical-wave loops");
            for constants in cases {
                let output = dispatch(&host, &shader, &root, &pipeline, constants, 128 * 4);
                let rounds = [constants[0].min(limit), constants[1].min(limit)];
                let sums = [
                    rounds[0] * (constants[2] + 63),
                    rounds[1] * (constants[3] + 127),
                ];
                for thread in 0..128u32 {
                    let wave = (thread / 64) as usize;
                    let got = &output[thread as usize * 4..thread as usize * 4 + 4];
                    assert_eq!(
                        got,
                        &[thread, sums[wave], sums[wave ^ 1], rounds[wave]],
                        "rotated={rotated}, limit={limit}, constants={constants:?}, thread={thread}: normal exit and native cross-wave LDS phase"
                    );
                }
            }
        }
    }
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("device remains valid after independent loops");
    eprintln!(
        "WAVE64_PAIR_LOOPS_PASS: group128=true cases={} cfg_shapes=2 limits=32,3 different_trip_counts=true zero_trip_wave=true empty_exec_wave=true rotated_exec_prefix=true limit_normal_exit=true native_group_barriers=true cross_wave_lds=true",
        cases.len() * 4
    );
}

/// Four logical wave64s in one 256-thread group. Each wave has a
/// different trip count and active prefix; wave 0 exits immediately while
/// wave 3 performs the most work. Every thread reads wave 3's LDS result
/// after the native group barrier, exercising four independent pair counters
/// plus the whole-group barrier that follows the divergent loops.
fn four_wave_loop_program(rotated: bool) -> NativeProgram {
    let mut words = vec![
        vop2(0x16, 1, 128 + 6, 0),  // thread / 64
        vop1(2, 6, vgpr(1)),        // logical wave index
        sop2(0, 12, 6, 0),          // trip count = wave index (0..3)
        sop2(0, 13, 6, 1),          // active prefix = 32 + wave index
        sop1(3, 15, 128),           // rounds = 0
        sop1(3, 16, 128),           // sum = 0
        vop2(0x1b, 2, 128 + 63, 0), // local lane = thread & 63
        vop2(0x1a, 4, 128 + 2, 0),  // LDS/output byte offset = thread * 4
        vop1(1, 5, 128),            // zero
    ];
    words.extend(ds(0x0d, 0, 4, 5));
    words.push(S_BARRIER);
    words.push(0xBF0A_0C0F); // s_cmp_lt_u32 rounds, trip count
    let exit = words.len();
    words.push(0); // s_cbranch_scc0 exit
    let enter = rotated.then(|| {
        let at = words.len();
        words.push(0); // first entry skips the iteration prefix
        at
    });
    let prefix = words.len();
    if rotated {
        words.push(sop2(0x0f, 126, 126, 18)); // restore the saved EXEC prefix
    }
    let body = words.len();
    if let Some(enter) = enter {
        words[enter] = branch(0xBF82_0000, enter, body);
    }
    words.extend([
        0x7D88_040D,         // v_cmp_gt_u32 vcc, active prefix, local lane
        sop1(0x24, 18, 106), // save EXEC; active prefix
        sop1(0x10, 7, 126),  // exact active count, including zero
    ]);
    words.extend(vop3(0x360, 17, vgpr(0), 128 + 63, 0)); // read logical lane 63
    words.extend([
        sop1(4, 126, 18),     // restore every lane of this logical wave
        sop2(0, 16, 16, 7),   // sum += popcount
        sop2(0, 16, 16, 17),  // sum += readlane(thread, 63)
        sop2(0, 15, 15, 129), // ++rounds
        0xBF0A_0C0F,          // s_cmp_lt_u32 rounds, trip count
    ]);
    let back = words.len();
    words.push(branch(
        0xBF85_0000,
        back,
        if rotated { prefix } else { body },
    ));
    let done = words.len();
    words[exit] = branch(0xBF84_0000, exit, done);
    words.push(vop1(1, 5, 16)); // v5 = this thread's logical-wave sum
    words.extend(ds(0x0d, 0, 4, 5));
    words.push(S_BARRIER); // native whole-group synchronization

    // Every thread reads the result written by thread 192 (wave 3, lane 0).
    // s2 is supplied as 192 * sizeof(u32) = 768 bytes.
    words.push(vop1(1, 9, 2));
    words.extend(ds(0x36, 10, 9, 0));
    words.push(vop1(1, 6, 15)); // v6 = rounds
    words.push(vop1(1, 7, 13)); // v7 = active prefix
    words.push(vop2(0x1a, 9, 128 + 4, 0)); // output byte offset
    for (field, value) in [5, 6, 10, 7].into_iter().enumerate() {
        words.extend(store(value, 9, (field * 4) as u16));
    }
    native_with_lds(&words, 256)
}

#[test]
#[ignore = "explicit NVIDIA wave32 pair-sync hardware acceptance"]
fn four_logical_waves_finish_different_loops_and_keep_group_barriers() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = nvidia_wave32();
    let constants = [0, 32, 768, 0];
    for rotated in [false, true] {
        let native = four_wave_loop_program(rotated);
        for limit in [32, 2] {
            let shader = validated(with_loop_limit(limit, || emitted(&native)));
            let (root, pipeline) = host
                .compute_pipeline(&shader)
                .expect("NVIDIA must accept four logical wave64s with independent loops");
            let output = dispatch(&host, &shader, &root, &pipeline, constants, 256 * 4);
            let rounds = [0u32, 1, 2, 3].map(|n| n.min(limit));
            let sums = std::array::from_fn::<_, 4, _>(|wave| {
                rounds[wave] * (32 + wave as u32 + wave as u32 * 64 + 63)
            });
            assert_eq!(
                output[192 * 4],
                sums[3],
                "thread 192 must publish wave 3's final sum before the group barrier"
            );
            for thread in 0..256u32 {
                let wave = (thread / 64) as usize;
                let got = &output[thread as usize * 4..thread as usize * 4 + 4];
                assert_eq!(
                    got,
                    &[sums[wave], rounds[wave], sums[3], 32 + wave as u32],
                    "rotated={rotated}, limit={limit}, thread={thread}: four-wave rendezvous and group barrier"
                );
            }
        }
    }
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("device remains valid after four independent logical waves");
    eprintln!(
        "WAVE64_PAIR_FOUR_WAVES_PASS: group256=true logical_waves=4 rotated_cfg=true trip_counts=0,1,2,3 active_prefixes=32..35 limit_normal_exit=true native_group_barrier=true cross_wave_lds=true"
    );
}

/// Guest DS accesses must not reach translator-owned wave64 state.
#[test]
#[ignore = "explicit NVIDIA wave32 guest LDS bounds acceptance"]
fn four_logical_waves_cannot_overwrite_private_lds() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = nvidia_wave32();
    let mut body = vec![
        vop2(0x1a, 4, 128 + 2, 0), // thread * 4
        vop2(0x25, 9, 0, 4),       // thread * 4 + s0
        vop1(1, 5, 129),           // one
    ];
    body.extend(ds(0x0d, 0, 4, 0));
    body.push(S_BARRIER);
    body.extend(ds(0x0d, 0, 9, 0));
    body.extend(ds(0x20, 6, 9, 5));
    body.extend(ds(0x36, 7, 9, 0));
    body.push(S_BARRIER);
    body.extend(ds(0x36, 8, 4, 0));
    body.extend(vop3(0x360, 17, vgpr(0), 128 + 63, 0));
    body.push(vop1(1, 10, 17));
    body.push(vop2(0x1a, 11, 128 + 4, 0));
    for (field, value) in [6, 7, 8, 10].into_iter().enumerate() {
        body.extend(store(value, 11, (field * 4) as u16));
    }
    let shader = validated(emitted(&native_with_lds(&body, 256)));
    let (root, pipeline) = host.compute_pipeline(&shader).expect("guarded LDS PSO");
    for offset in [0u32, 1024, 1040, 0xffff_fc00] {
        let out = dispatch(&host, &shader, &root, &pipeline, [offset, 0, 0, 0], 256 * 4);
        for thread in 0..256u32 {
            let valid = offset == 0;
            let expected = [
                if valid { thread } else { 0 },
                if valid { thread + 1 } else { 0 },
                thread + u32::from(valid),
                (thread / 64) * 64 + 63,
            ];
            assert_eq!(
                &out[thread as usize * 4..thread as usize * 4 + 4],
                &expected,
                "offset={offset:#x}, thread={thread}"
            );
        }
    }
    unsafe { host.device.GetDeviceRemovedReason() }.expect("guarded guest LDS device");
    eprintln!(
        "WAVE64_GUEST_LDS_BOUNDS_PASS: valid=true out_of_bounds=true private_counter_protected=true"
    );
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RegisterPrefix {
    ScalarCopy,
    MaskedFirstLane,
}

const PREFIX_CANARY: u32 = 0x51F1_5EED;

/// A mask is selected without a branch in the prefix: lane `i` is active
/// iff `(i ^ lane_xor) < count`. This includes lower/upper halves, lane 63,
/// full EXEC and empty EXEC, while using only two input words for masks.
const fn prefix_mask(count: u32, lane_xor: u32) -> u32 {
    count | (lane_xor << 8)
}

/// Unlike the older EXEC-only prefix fixture, both newly allowed scalar
/// instructions affect observable results. The first entry skips the
/// prefix. Every later entry transfers a value to s23, consumed by the next
/// body and also stored after exit, so an extra prefix on a forced exit is
/// detectable even when it would not change the final sum.
fn register_prefix_program(prefix_kind: RegisterPrefix, threads: u32) -> NativeProgram {
    assert!(matches!(threads, 128 | 256 | 1024));
    let mut words = vec![
        vop2(0x16, 1, 128 + 6, 0),
        vop1(2, 6, vgpr(1)),    // s6 = logical wave
        sop2(0x0e, 27, 6, 129), // s27 = wave parity
        0xBF06_801B,
        sop2(0x0a, 12, 0, 1), // selected trip count
        0xBF06_801B,
        sop2(0x0a, 13, 2, 3), // selected packed mask
        sop2(0x0e, 20, 13, 255),
        127,                         // active count
        sop2(0x20, 21, 13, 128 + 8), // lane xor
        sop1(3, 15, 128),
        sop1(3, 16, 128),           // rounds=0, sum=0
        sop1(3, 22, 128 + 17),      // initial next-prefix source
        sop2(0, 23, 6, 128 + 5),    // carry seed = wave+5
        vop2(0x1b, 2, 128 + 63, 0), // local lane
        vop2(0x1d, 3, 21, 2),       // lane ^ selected xor
        0x7D88_0614,                // v_cmp_gt_u32 vcc, s20, v3
        sop1(4, 24, 106),           // immutable selected mask
        sop1(4, 18, 126),           // full EXEC for every body
        vop2(0x25, 11, 22, 0),      // v11 = thread+17, all lanes defined
        vop2(0x1a, 4, 128 + 2, 0),
        vop1(1, 5, 128),
    ];
    words.extend(ds(0x0d, 0, 4, 5)); // initialize this thread's LDS word
    words.push(S_BARRIER);
    words.push(0xBF0A_0C0F); // zero-trip guard
    let exit = words.len();
    words.push(0);
    let enter = words.len();
    words.push(0); // first entry skips the prefix
    let prefix = words.len();
    words.push(sop2(0x0f, 126, 18, 24)); // EXEC = full & selected mask
    if prefix_kind == RegisterPrefix::MaskedFirstLane {
        words.push(vop1(2, 22, vgpr(11))); // scalar result from active logical lane
    }
    words.extend([
        sop1(3, 23, 22),  // ordinary SGPR copy, live in body AND exit
        sop1(4, 126, 18), // restore all lanes before the body
    ]);
    let body = words.len();
    words[enter] = branch(0xBF82_0000, enter, body);
    words.extend([
        sop2(0, 16, 16, 23),       // sum += transferred carry
        sop2(0, 15, 15, 129),      // ++rounds
        sop2(0, 22, 15, 128 + 17), // source for scalar-copy prefix
        vop2(0x25, 11, 22, 0),     // source for first-lane prefix, all lanes
        0xBF0A_0C0F,               // rounds < requested trips
    ]);
    let latch = words.len();
    words.push(branch(0xBF85_0000, latch, prefix));
    let done = words.len();
    words[exit] = branch(0xBF84_0000, exit, done);
    words.extend([
        sop2(0x1e, 26, 15, 128 + 8), // marker = (rounds<<8)+wave+1
        sop2(0, 26, 26, 6),
        sop2(0, 26, 26, 129),
        vop1(1, 5, 16),
        vop1(1, 6, 23),
        vop1(1, 7, 15),
        vop1(1, 10, 26),
    ]);
    words.extend(ds(0x0d, 0, 4, 10)); // marker independent of first-lane data
    words.push(S_BARRIER); // preserved on ordinary AND limited exit
    words.extend([
        vop2(0x1d, 8, 128 + 64, 0),
        vop2(0x1a, 8, 128 + 2, 8), // neighbouring logical wave, same lane
    ]);
    words.extend(ds(0x36, 8, 8, 0)); // partner's post-loop marker
    words.extend([
        vop1(1, 10, 13),
        vop1(1, 12, 255),
        PREFIX_CANARY,
        vop2(0x1a, 9, 128 + 5, 0),
    ]);
    for (field, value) in [0, 5, 6, 7, 8, 10, 11, 12].into_iter().enumerate() {
        words.extend(store(value, 9, (field * 4) as u16));
    }
    let mut native = native_of(&words, true, threads);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: (5 << 1) | ((threads * 4).div_ceil(512) << 15),
        threads: [threads, 1, 1],
    });
    native
}

fn register_prefix_expected(
    kind: RegisterPrefix,
    inputs: [u32; 4],
    limit: u32,
    wave: u32,
) -> [u32; 4] {
    let parity = (wave & 1) as usize;
    let rounds = inputs[parity].min(limit);
    let mask = inputs[parity + 2];
    let active_count = mask & 127;
    let lane_xor = mask >> 8;
    // The existing exact first-lane contract selects console lane zero
    // when EXEC is empty. Every lane of v11 was initialized before masking.
    let first = (0..64)
        .find(|lane| (*lane ^ lane_xor) < active_count)
        .unwrap_or(0);
    let selected = if kind == RegisterPrefix::MaskedFirstLane {
        wave * 64 + first
    } else {
        0
    };
    let seed = wave + 5;
    let mut carry = seed;
    let mut sum = 0;
    for round in 0..rounds {
        if round != 0 {
            carry = 17 + round + selected;
        }
        sum += carry;
    }
    [sum, carry, rounds, (rounds << 8) + wave + 1]
}

#[test]
fn ordinary_scalar_and_masked_firstlane_prefixes_keep_the_rotated_cfg() {
    for kind in [RegisterPrefix::ScalarCopy, RegisterPrefix::MaskedFirstLane] {
        let native = register_prefix_program(kind, 128);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("register-prefix ISA");
        let order = ir::reverse_postorder(&p.blocks);
        let mut place = vec![usize::MAX; p.blocks.len()];
        for (position, &block) in order.iter().enumerate() {
            place[block] = position;
        }
        let (_, prefix) = p
            .blocks
            .iter()
            .enumerate()
            .find(|&(block, data)| {
                data.insts.iter().any(|inst| inst.name() == "s_mov_b32")
                    && matches!(data.exit, ir::Exit::Jump(header) if place[header] <= place[block])
            })
            .expect("ordinary scalar copy must remain on the rotated plain-Jump backedge");
        assert_eq!(
            prefix
                .insts
                .iter()
                .any(|inst| inst.name() == "v_readfirstlane_b32"),
            kind == RegisterPrefix::MaskedFirstLane
        );
        // The guest barriers must survive public exact recovery even when
        // the limiter can force normal exit before the requested trip count.
        let _ = with_loop_limit(3, || emitted(&native));
    }
}

#[test]
#[ignore = "explicit NVIDIA wave32 pair-sync hardware acceptance"]
fn rotated_register_prefixes_keep_masked_firstlane_values_and_normal_exit() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = nvidia_wave32();
    let cases = [
        ("zero/upper", [0, 5, prefix_mask(0, 0), prefix_mask(32, 32)]),
        (
            "lower/upper",
            [5, 1, prefix_mask(31, 0), prefix_mask(32, 32)],
        ),
        (
            "upper/lower",
            [7, 2, prefix_mask(17, 32), prefix_mask(33, 0)],
        ),
        ("last/empty", [6, 4, prefix_mask(1, 63), prefix_mask(0, 0)]),
        ("empty/full", [3, 9, prefix_mask(0, 0), prefix_mask(64, 0)]),
        ("full/last", [1, 7, prefix_mask(64, 0), prefix_mask(1, 63)]),
    ];
    for threads in [128, 256, 1024] {
        for kind in [RegisterPrefix::ScalarCopy, RegisterPrefix::MaskedFirstLane] {
            let native = register_prefix_program(kind, threads);
            for limit in [32, 3] {
                let shader = validated(with_loop_limit(limit, || emitted(&native)));
                let (root, pipeline) = host
                    .compute_pipeline(&shader)
                    .expect("NVIDIA must accept exact register-prefix rendezvous loops");
                for (label, inputs) in cases {
                    let output = dispatch(&host, &shader, &root, &pipeline, inputs, threads * 8);
                    for thread in 0..threads {
                        let wave = thread / 64;
                        let [sum, carry, rounds, _] =
                            register_prefix_expected(kind, inputs, limit, wave);
                        let partner = register_prefix_expected(kind, inputs, limit, wave ^ 1)[3];
                        let expected = [
                            thread,
                            sum,
                            carry,
                            rounds,
                            partner,
                            inputs[(wave & 1) as usize + 2],
                            thread + 17 + rounds,
                            PREFIX_CANARY,
                        ];
                        let got = &output[thread as usize * 8..thread as usize * 8 + 8];
                        if got != &expected {
                            eprintln!(
                                "WAVE64_REGISTER_PREFIX_FAILURE: group={threads} kind={kind:?} limit={limit} case={label} inputs={inputs:?} first_thread={thread}"
                            );
                            let mut waves = vec![0, 1, threads / 64 - 2, threads / 64 - 1];
                            waves.sort_unstable();
                            waves.dedup();
                            for representative_wave in waves {
                                for lane in [0, 31, 32, 63] {
                                    let t = representative_wave * 64 + lane;
                                    let [s, c, r, _] = register_prefix_expected(
                                        kind,
                                        inputs,
                                        limit,
                                        representative_wave,
                                    );
                                    let p = register_prefix_expected(
                                        kind,
                                        inputs,
                                        limit,
                                        representative_wave ^ 1,
                                    )[3];
                                    let want = [
                                        t,
                                        s,
                                        c,
                                        r,
                                        p,
                                        inputs[(representative_wave & 1) as usize + 2],
                                        t + 17 + r,
                                        PREFIX_CANARY,
                                    ];
                                    eprintln!(
                                        "WAVE64_REGISTER_PREFIX_LANE: thread={t} got={:?} expected={want:?}",
                                        &output[t as usize * 8..t as usize * 8 + 8]
                                    );
                                }
                            }
                            let complete = output
                                .chunks_exact(8)
                                .take(threads as usize)
                                .filter(|row| row[7] == PREFIX_CANARY)
                                .count();
                            eprintln!(
                                "WAVE64_REGISTER_PREFIX_POST_BARRIER: complete_rows={complete}/{threads}"
                            );
                            let p = ir::build(&native.code, native.wave64, native.vgprs)
                                .expect("failure fixture IR");
                            eprintln!(
                                "WAVE64_REGISTER_PREFIX_RPO: {:?}",
                                ir::reverse_postorder(&p.blocks)
                            );
                            for (block, data) in p.blocks.iter().enumerate() {
                                eprintln!(
                                    "WAVE64_REGISTER_PREFIX_BLOCK: block={block} offset={} preds={:?} exit={:?} instructions={:?}",
                                    data.offset,
                                    data.preds,
                                    data.exit,
                                    data.insts
                                        .iter()
                                        .map(|inst| (inst.machine.offset, inst.name()))
                                        .collect::<Vec<_>>()
                                );
                            }
                        }
                        assert_eq!(
                            got, &expected,
                            "group={threads}, {kind:?}, limit={limit}, {label}, inputs={inputs:?}, thread={thread}: prefix value/normal exit/full-group barrier"
                        );
                    }
                }
            }
        }
    }
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("device valid after register-prefix groups");
    eprintln!(
        "WAVE64_REGISTER_PREFIX_PASS: groups=128,256,1024 logical_waves_max=16 cases={} scalar_copy=true masked_firstlane=true upper_half=true empty_exec_lane0=true observable_prefix=true limits=32,3 normal_exit=true native_group_barriers=true cross_wave_lds=true",
        cases.len() * 12
    );
}

/// No guest LDS, lane reads, MBCNT, DPP, numeric EXEC masks or wave-wide
/// branches: first-lane reads alone must select the exact logical64 path.
/// The comparison-derived EXEC mask selects `(lane ^ xor) < count`.
fn firstlane_only_program(threads: u32) -> NativeProgram {
    let mut words = vec![
        vop2(0x16, 1, 128 + 6, 0),
        vop1(2, 6, vgpr(1)),    // s6 = logical wave
        sop2(0x0e, 27, 6, 129), // parity
        0xBF06_801B,
        sop2(0x0a, 12, 0, 2), // count: s0 or s2
        0xBF06_801B,
        sop2(0x0a, 13, 1, 3), // xor: s1 or s3
        vop2(0x1b, 2, 128 + 63, 0),
        vop2(0x1d, 3, 13, 2),       // local lane ^ selected xor
        vop2(0x25, 4, 128 + 17, 0), // source differs across both halves
        0x7D88_060C,                // v_cmp_gt_u32 vcc, s12, v3
        sop1(4, 18, 126),           // save full EXEC
        sop2(0x0f, 126, 18, 106),   // EXEC = full & comparison
        vop1(2, 7, vgpr(4)),        // the observable logical64 first lane
        sop1(4, 126, 18),           // every lane writes its own result
        vop1(1, 5, 7),
        vop1(1, 6, 255),
        PREFIX_CANARY,
        vop2(0x1a, 9, 128 + 4, 0),
    ];
    for (field, value) in [0, 5, 4, 6].into_iter().enumerate() {
        words.extend(store(value, 9, (field * 4) as u16));
    }
    native_of(&words, true, threads)
}

#[test]
fn firstlane_only_selects_pair_sync_without_other_wave_operations() {
    with_policy(true, || {
        for threads in [128, 256, 1024] {
            let native = firstlane_only_program(threads);
            let StageIo::Cs(cs) = native.io else {
                panic!("compute fixture");
            };
            assert_eq!(cs.lds_bytes(), 0, "guest LDS must not activate rendezvous");
            let p = ir::build(&native.code, native.wave64, native.vgprs)
                .expect("firstlane-only GFX10 ISA");
            let st = structure::structure(&p).expect("firstlane-only structure");
            assert!(
                st.wide.is_empty(),
                "a widened branch must not activate rendezvous"
            );
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("firstlane-only resources");
            let io = io::raise(&p, &native).expect("firstlane-only compute I/O");
            let lowered = lower::lower_counted(
                &lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                },
                false,
            )
            .expect("first-lane-only exact lowering");
            assert_eq!(lowered.wave_size, Some(32), "group={threads}");
            assert!(
                lowered.wave64_pair_sync,
                "group={threads}: first-lane reads alone require a logical64 rendezvous"
            );
        }
    });
}

#[test]
#[ignore = "explicit NVIDIA wave32 pair-sync hardware acceptance"]
fn firstlane_only_reads_exact_logical64_masked_values() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = nvidia_wave32();
    // Per even/odd logical wave: [active count, lane xor]. The source is
    // thread+17, so a host-local first lane disagrees in the other half.
    let cases = [
        ("full/full", [64, 0, 64, 0]),
        ("upper/last", [32, 32, 1, 63]),
        ("last/upper", [1, 63, 32, 32]),
        ("empty/empty", [0, 0, 0, 32]),
        ("empty/lower33", [0, 0, 33, 0]),
        ("lower31/upper17", [31, 0, 17, 32]),
    ];
    for threads in [128, 256, 1024] {
        let native = firstlane_only_program(threads);
        let shader = validated(emitted(&native));
        let (root, pipeline) = host
            .compute_pipeline(&shader)
            .expect("NVIDIA must accept exact first-lane-only rendezvous");
        for (label, inputs) in cases {
            let output = dispatch(&host, &shader, &root, &pipeline, inputs, threads * 4);
            for thread in 0..threads {
                let wave = thread / 64;
                let parity = (wave & 1) as usize;
                let count = inputs[parity * 2];
                let xor = inputs[parity * 2 + 1];
                let first = (0..64).find(|lane| (*lane ^ xor) < count).unwrap_or(0);
                let expected = [thread, wave * 64 + first + 17, thread + 17, PREFIX_CANARY];
                assert_eq!(
                    &output[thread as usize * 4..thread as usize * 4 + 4],
                    &expected,
                    "group={threads}, {label}, inputs={inputs:?}, thread={thread}: firstlane-only exact logical64 value"
                );
            }
        }
    }
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("device valid after first-lane-only groups");
    eprintln!(
        "WAVE64_FIRSTLANE_ONLY_PASS: groups=128,256,1024 cases={} no_guest_lds=true no_other_wave_triggers=true full_exec=true upper_exec=true empty_exec_lane0=true",
        cases.len() * 3
    );
}

#[test]
fn pair_backend_refuses_missing_capability_and_partial_logical_waves() {
    for (threads, capability) in [(128, false), (96, true)] {
        let native = mask_program(threads);
        with_policy(capability, || {
            assert!(
                !lower::paired_wave64(&native),
                "{threads} threads, capability={capability}"
            );
            let p =
                ir::build(&native.code, native.wave64, native.vgprs).expect("negative fixture ISA");
            let st = structure::structure(&p).expect("negative fixture structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("negative fixture resources");
            let io = io::raise(&p, &native).expect("negative fixture compute I/O");
            let result = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            });
            match result {
                Ok(lowered) => assert_eq!(
                    lowered.wave_size,
                    Some(64),
                    "an unsupported rendezvous must not claim a native wave32 lowering"
                ),
                Err(ShaderError::Unsupported { .. }) => {}
                Err(error) => panic!("unexpected negative fixture error: {error}"),
            }
        });
    }
}

#[test]
fn invalid_compute_shapes_are_rejected_before_pair_sync_layout() {
    // Keep the earlier-stage fixture valid so this specifically tests the
    // lower_counted boundary, before any thread-count/layout arithmetic.
    let valid = mask_program(128);
    let p = ir::build(&valid.code, valid.wave64, valid.vgprs).expect("valid fixture ISA");
    let st = structure::structure(&p).expect("valid fixture structure");
    let res = resource::track(&p, &valid.layout, valid.stage, Some(&st))
        .expect("valid fixture resources");
    let io = io::raise(&p, &valid).expect("valid fixture compute I/O");
    with_policy(true, || {
        for threads in [[u32::MAX, 2, 2], [0, 1, 1], [1025, 1, 1]] {
            let mut native = mask_program(128);
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: (5 << 1) | (1 << 15),
                threads,
            });
            assert!(
                !lower::paired_wave64(&native),
                "invalid shape {threads:?} must not select rendezvous"
            );
            for counted in [false, true] {
                let result = lower::lower_counted(
                    &lower::Parts {
                        native: &native,
                        p: &p,
                        st: &st,
                        io: &io,
                        res: &res,
                        inputs: Vec::new(),
                        outputs: Vec::new(),
                        prims: Vec::new(),
                        mesh_stride: 0,
                    },
                    counted,
                );
                match result {
                    Err(ShaderError::Unsupported { what, .. }) => {
                        assert_eq!(
                            what, "an invalid compute thread-group size",
                            "shape={threads:?}, counted={counted}: reject at the size guard"
                        );
                    }
                    Ok(_) => panic!("invalid shape {threads:?}, counted={counted} was accepted"),
                    Err(error) => panic!("invalid shape {threads:?}, counted={counted}: {error}"),
                }
            }
        }
    });
}

#[test]
fn pair_sync_capability_separates_cache_keys_and_restores_thread_policy() {
    let before_wave = lower::TEST_HOST_WAVE.get();
    let before_pair = lower::TEST_WAVE64_PAIR_SYNC.get();
    let before_settings = lower::host_settings();
    let before_fingerprint = super::super::translation_fingerprint();
    let keys = || {
        (
            lower::host_settings(),
            super::super::translation_fingerprint(),
        )
    };
    let (disabled_settings, disabled_fingerprint) = with_policy(false, keys);
    let (enabled_settings, enabled_fingerprint) = with_policy(true, keys);
    assert_eq!(&disabled_settings[..5], &enabled_settings[..5]);
    assert_eq!(disabled_settings[0], 32);
    assert_ne!(
        disabled_settings, enabled_settings,
        "native PSO cache must distinguish the pair backend"
    );
    assert_ne!(
        disabled_fingerprint, enabled_fingerprint,
        "disk shader cache must distinguish the pair backend"
    );
    assert_eq!(lower::TEST_HOST_WAVE.get(), before_wave);
    assert_eq!(lower::TEST_WAVE64_PAIR_SYNC.get(), before_pair);
    assert_eq!(lower::host_settings(), before_settings);
    assert_eq!(super::super::translation_fingerprint(), before_fingerprint);
}
