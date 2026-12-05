//! Explicit acceptance of a captured wave64 compute shader on NVIDIA.
//!
//! The capture remains outside the repository. Set SCARLETT_WAVE64_CAPTURE
//! to its local path and run this ignored test in a fresh process. Missing
//! capture, validator, hardware or pipeline support is a failure, not a skip.
//! This checks the public translation path, DXIL validation and native PSO
//! creation; it does not dispatch a game shader without its real arguments.

use super::{
    host::{Dispatch, Host, Root, View},
    lower,
    validator::Validator,
};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, StageIo};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12CreateDevice,
    ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
    IDXGIFactory4,
};

const CAPTURE_DIGEST: [u8; 16] = [
    0x50, 0xcf, 0x28, 0x32, 0x8b, 0x58, 0x05, 0x3d, 0xa8, 0x9a, 0x8d, 0xa0, 0x1a, 0xa1, 0x23, 0xc6,
];
const A1BF_CAPTURE_DIGEST: [u8; 16] = [
    0xfd, 0xb7, 0x31, 0x2e, 0x9c, 0xb7, 0xae, 0x10, 0xea, 0x5a, 0x9e, 0xff, 0x98, 0x9b, 0x34, 0x85,
];

/// Limit only this test thread's translation. Restoration also runs when
/// translation or an assertion panics, without changing production policy.
fn with_host_wave32<T>(run: impl FnOnce() -> T) -> T {
    struct Restore {
        wave: Option<u32>,
        pair_sync: Option<bool>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            lower::TEST_HOST_WAVE.set(self.wave);
            lower::TEST_WAVE64_PAIR_SYNC.set(self.pair_sync);
        }
    }
    let _restore = Restore {
        wave: lower::TEST_HOST_WAVE.replace(Some(32)),
        pair_sync: lower::TEST_WAVE64_PAIR_SYNC.replace(Some(true)),
    };
    run()
}

/// Create the same native NVIDIA capability profile used by the production
/// D3D12 device path. The returned host is retained for PSO creation/dispatch.
fn nvidia_wave32_host() -> Host {
    let host = Host::new(false).expect("native NVIDIA SM6.6 device required");
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    let adapter = unsafe {
        let factory: IDXGIFactory4 =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("native DXGI factory");
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .expect("adapter for the actual D3D12 device");
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                std::mem::size_of_val(&waves) as u32,
            )
            .expect("actual native wave capabilities");
        adapter.GetDesc1().expect("actual adapter description")
    };
    let length = adapter
        .Description
        .iter()
        .position(|&word| word == 0)
        .unwrap_or(adapter.Description.len());
    let name = String::from_utf16_lossy(&adapter.Description[..length]);
    assert_eq!(adapter.VendorId, 0x10de, "NVIDIA hardware required");
    assert_eq!(adapter.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    assert!(waves.WaveOps.as_bool());
    assert_eq!(waves.WaveLaneCountMin, 32);
    assert_eq!(waves.WaveLaneCountMax, 32);
    lower::set_host_max_wave(waves.WaveLaneCountMax);
    lower::set_host_wave64_pair_sync(true);
    eprintln!(
        "A1BF_NVIDIA: name={name:?} vendor=0x{:04x} min_wave={} max_wave={} wave_ops={} pair_sync=enabled",
        adapter.VendorId,
        waves.WaveLaneCountMin,
        waves.WaveLaneCountMax,
        waves.WaveOps.as_bool()
    );
    host
}

/// Select the real AMD adapter instead of the default NVIDIA device. AMD's
/// 32..64 wave range exercises the native wave64 path, not NVIDIA pair-sync.
fn amd_wave64_host() -> Host {
    unsafe {
        let factory: IDXGIFactory4 =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("native DXGI factory");
        for index in 0..16 {
            let Ok(adapter) = factory.EnumAdapters1(index) else {
                break;
            };
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.VendorId != 0x1002 || desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                .expect("AMD D3D12 feature-level 12.0 device");
            let device = device.expect("AMD D3D12 device");
            let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut waves).cast(),
                    std::mem::size_of_val(&waves) as u32,
                )
                .expect("AMD native wave capabilities");
            let length = desc
                .Description
                .iter()
                .position(|&word| word == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..length]);
            assert!(waves.WaveOps.as_bool());
            assert_eq!(waves.WaveLaneCountMin, 32);
            assert_eq!(waves.WaveLaneCountMax, 64);
            lower::set_host_max_wave(64);
            lower::set_host_wave64_pair_sync(false);
            lower::set_host_rdna(true);
            lower::set_host_rdna4(false);
            eprintln!(
                "A1BF_AMD: name={name:?} vendor=0x{:04x} min_wave={} max_wave={} wave_ops={} pair_sync=disabled",
                desc.VendorId,
                waves.WaveLaneCountMin,
                waves.WaveLaneCountMax,
                waves.WaveOps.as_bool()
            );
            return Host { device };
        }
        panic!("no physical AMD D3D12 adapter with native wave64 support");
    }
}

#[test]
#[ignore = "explicit captured shader and NVIDIA hardware acceptance"]
fn captured_wave64_cs128_public_translation_validates_and_creates_nvidia_pipeline() {
    let path = std::env::var_os("SCARLETT_WAVE64_CAPTURE")
        .map(std::path::PathBuf::from)
        .expect("set SCARLETT_WAVE64_CAPTURE to the captured .compute.cdxil file");
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("required wave64 capture {}: {error}", path.display()));
    let container = Container::parse(&bytes).expect("captured shader must be a valid container");
    assert_eq!(
        container.digest, CAPTURE_DIGEST,
        "SCARLETT_WAVE64_CAPTURE names another shader"
    );
    let part = container
        .part(FourCC::DXIL)
        .or_else(|| container.part(FourCC::ACCC))
        .expect("captured container must contain its native program");
    let native = crate::native_programs(part.data)
        .expect("parse captured native program")
        .into_iter()
        .find(|program| program.stage == HwStage::Cs)
        .expect("captured shader must contain a compute program");
    assert!(
        native.wave64,
        "the regression requires a native wave64 shader"
    );
    let StageIo::Cs(io) = &native.io else {
        panic!("compute stage I/O required")
    };
    assert_eq!(
        io.threads,
        [128, 1, 1],
        "the regression requires the captured 128-thread group"
    );
    eprintln!(
        "WAVE64_CAPTURE_INPUT: path={:?} bytes={} digest=50cf28328b58053da89a8da01aa123c6 stage=Cs threads=128x1x1 native_wave64=true",
        path,
        bytes.len(),
    );

    // Exercise the same entry point as pipeline creation. Do not construct
    // a manually widened structure or call the lowerer directly here.
    let mut translated = with_host_wave32(|| super::translate(&bytes)).expect(
        "public emit::translate must recover the captured wave64 shader for 32-lane hardware",
    );
    assert_eq!(translated.stage, HwStage::Cs);
    assert!(!translated.dxil.is_empty());
    eprintln!(
        "WAVE64_CAPTURE_TRANSLATED: public_translate=true forced_host_wave=32 pair_sync=true dxil_bytes={}",
        translated.dxil.len()
    );

    let validator_path = Validator::default_path();
    let mut validator = Validator::load(validator_path.as_deref())
        .unwrap_or_else(|error| panic!("required DXIL validator {:?}: {error}", validator_path));
    let validator_version = validator.version();
    validator
        .validate(&mut translated.dxil)
        .expect("captured shader's public translation must pass DXIL validation");
    eprintln!(
        "WAVE64_CAPTURE_VALIDATED: validator_path={validator_path:?} validator_version={validator_version:?}"
    );

    let host = Host::new(false).expect("this acceptance requires an actual NVIDIA SM6.6 device");
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: all queries use a live D3D12 device and correctly sized output
    // descriptions; the adapter is resolved from that exact device's LUID.
    let adapter = unsafe {
        let factory: IDXGIFactory4 =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("native DXGI factory");
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .expect("adapter for the actual D3D12 device");
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                std::mem::size_of_val(&waves) as u32,
            )
            .expect("actual native wave capabilities");
        adapter.GetDesc1().expect("actual adapter description")
    };
    let length = adapter
        .Description
        .iter()
        .position(|&word| word == 0)
        .unwrap_or(adapter.Description.len());
    let name = String::from_utf16_lossy(&adapter.Description[..length]);
    eprintln!(
        "WAVE64_CAPTURE_ADAPTER: description={name:?} vendor_id={:#06x} device_id={:#06x} min_wave={} max_wave={} wave_ops={}",
        adapter.VendorId,
        adapter.DeviceId,
        waves.WaveLaneCountMin,
        waves.WaveLaneCountMax,
        waves.WaveOps.as_bool(),
    );
    assert_eq!(
        adapter.VendorId, 0x10de,
        "NVIDIA hardware is required for this acceptance"
    );
    assert_eq!(
        adapter.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
        0,
        "software adapters do not satisfy this gate"
    );
    assert!(
        waves.WaveOps.as_bool(),
        "native wave operations are required"
    );
    assert_eq!(waves.WaveLaneCountMin, 32);
    assert_eq!(
        waves.WaveLaneCountMax, 32,
        "must test wave64 emulation on 32-lane-only hardware"
    );

    let (_root, _pipeline) = host
        .compute_pipeline(&translated)
        .expect("validated captured shader must create a native NVIDIA compute pipeline");
    // No target dispatch: the capture does not include its game buffers,
    // descriptor bindings, constants or expected output.
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("native device remains valid after captured compute PSO creation");
    eprintln!(
        "WAVE64_CAPTURE_ACCEPTANCE_PASS: digest=50cf28328b58053da89a8da01aa123c6 threads=128 native_wave64=true forced_host_wave=32 pair_sync=true public_translate=true dxil_validation=true vendor_id=0x10de max_wave=32 native_pso=true target_dispatch=false"
    );
}

/// A1BF is a 256-thread wave64 program whose group barriers and LDS exchanges
/// exercise the paired-wave backend. Synthetic descriptors keep the capture
/// independent of the original game's allocations while preserving the
/// descriptor-table layout and the captured resource sizes.
#[test]
#[ignore = "explicit A1BF capture, NVIDIA hardware and synthetic-resource dispatch"]
fn captured_a1bf_wave64_cs256_dispatches_on_nvidia_with_synthetic_resources() {
    let path = std::env::var_os("SCARLETT_A1BF_CAPTURE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(
            r"C:\Games\GTA6.Xbox.v1.0.2.1\work\stage4-shader-save-a1bf-20261201\a1bf269d5b19f025.compute.cdxil"
        ));
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("required A1BF capture {}: {error}", path.display()));
    let container = Container::parse(&bytes).expect("A1BF container must parse");
    assert_eq!(
        container.digest, A1BF_CAPTURE_DIGEST,
        "SCARLETT_A1BF_CAPTURE names another shader"
    );
    let part = container
        .part(FourCC::DXIL)
        .or_else(|| container.part(FourCC::ACCC))
        .expect("A1BF container must contain its native program");
    let native = crate::native_programs(part.data)
        .expect("parse A1BF native program")
        .into_iter()
        .find(|program| program.stage == HwStage::Cs)
        .expect("A1BF must contain a compute program");
    assert!(native.wave64, "A1BF must be a native wave64 program");
    let StageIo::Cs(io) = &native.io else {
        panic!("A1BF compute stage I/O required")
    };
    assert_eq!(io.threads, [256, 1, 1]);
    assert_eq!(io.lds_bytes(), 2560);
    eprintln!(
        "A1BF_INPUT: bytes={} threads=256x1x1 native_wave64=true lds_bytes=2560",
        bytes.len()
    );

    // This test runs alone in a fresh process, so policy OnceLocks are set
    // before translation. The host profile is queried from the actual adapter.
    let host = nvidia_wave32_host();
    unsafe {
        std::env::remove_var("SCARLETT_WAVE_WIDE");
        std::env::remove_var("SCARLETT_WAVE_WIDE_DENY_HASH");
        std::env::set_var("SCARLETT_GROUP_SYNC", "2");
        std::env::set_var("SCARLETT_WAVE_WHY", "1");
    }
    let translation_started = std::time::Instant::now();
    let mut translated = super::translate(&bytes)
        .expect("A1BF must use the automatic paired-wave path on NVIDIA wave32 hardware");
    let translation_elapsed = translation_started.elapsed();
    eprintln!(
        "A1BF_TRANSLATION: elapsed_ms={:.3} dxil_bytes={}",
        translation_elapsed.as_secs_f64() * 1000.0,
        translated.dxil.len()
    );
    assert_eq!(translated.stage, HwStage::Cs);
    assert_eq!(translated.user_data_dwords(), 8);
    let validator_path = Validator::default_path();
    let mut validator = Validator::load(validator_path.as_deref())
        .unwrap_or_else(|error| panic!("required DXIL validator {:?}: {error}", validator_path));
    validator
        .validate(&mut translated.dxil)
        .expect("A1BF translated DXIL must validate");

    let pso_started = std::time::Instant::now();
    let (root, pipeline) = host
        .compute_pipeline(&translated)
        .expect("validated A1BF shader must create a native NVIDIA PSO");
    eprintln!(
        "A1BF_PSO: elapsed_ms={:.3}",
        pso_started.elapsed().as_secs_f64() * 1000.0
    );
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("NVIDIA device remains valid after A1BF PSO creation");

    // Slot 0 has a 64-KiB CBV at descriptor 101 (table offset 808 dwords).
    // Slot 1 starts at descriptor 256 (byte offset 8192) with three UAVs.
    let dummy_cbv = [0u32; 64];
    let mut cbv = vec![0u32; 16 * 1024]; // captured 64-KiB CBV, including register 151
    cbv[604] = 1;
    cbv[605] = 1;
    let typed_a = vec![0x3f80_0000u32; 8160 * 4];
    let typed_b = vec![0x4000_0000u32; 8160 * 4];
    let raw = {
        let mut data = vec![0u32; 256];
        // One full 256-thread work tile in group 0; the remaining
        // groups carry explicit zero-work records. All 32 groups still
        // execute their independent wave64 rendezvous and guest barriers.
        data[0] = 256;
        data
    };
    let mut views = Vec::with_capacity(259);
    for _ in 0..101 {
        views.push(View::Cbv(&dummy_cbv));
    }
    views.push(View::Cbv(&cbv)); // descriptor 101: root CBV
    for _ in 102..256 {
        views.push(View::Cbv(&dummy_cbv));
    }
    views.push(View::RawUavData(&raw)); // descriptor 256: captured 1024-byte raw UAV
    views.push(View::TypedUav {
        data: &typed_a,
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        elem_bytes: 16,
    });
    views.push(View::TypedUav {
        data: &typed_b,
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        elem_bytes: 16,
    });
    let mut user_data = vec![0u32; 8];
    user_data[4] = 0;
    user_data[5] = 8192; // descriptor-heap byte offset for descriptor 256
    let repeats = 64;
    super::host::DISPATCH_REPEAT.set(repeats);
    let started = std::time::Instant::now();
    let output_result = host.dispatch(
        &root,
        &pipeline,
        &Dispatch {
            roots: vec![(0, Root::Constants(user_data))],
            views: &views,
            samplers: &[],
            groups: [32, 1, 1],
        },
    );
    let elapsed = started.elapsed();
    let gpu = super::host::LAST_GPU_TIMING
        .with(|last| last.get())
        .expect("D3D12 GPU timestamp queries must be available");
    super::host::DISPATCH_REPEAT.set(1);
    let output =
        output_result.expect("A1BF 32-group synthetic dispatch must complete without a GPU hang");
    eprintln!(
        "A1BF_DISPATCH_LATENCY: dispatches={repeats} groups=32x1x1 host_end_to_end_ms={:.3} average_host_us={:.2} gpu_ms={:.3} average_gpu_us={:.2} gpu_ticks={} gpu_frequency_hz={}",
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1_000_000.0 / f64::from(repeats),
        gpu.elapsed_ns as f64 / 1_000_000.0,
        gpu.elapsed_ns as f64 / 1_000.0 / f64::from(repeats),
        gpu.ticks,
        gpu.frequency_hz
    );
    assert_eq!(output.len(), 3);
    assert_eq!(output[0].len(), 256);
    assert_eq!(
        output[0], raw,
        "raw input records must remain unchanged after dispatch"
    );
    assert_eq!(output[1].len(), 8160 * 4);
    assert_eq!(output[2].len(), 8160 * 4);
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("NVIDIA device remains valid after A1BF dispatch");
    let checksums: Vec<u32> = output
        .iter()
        .map(|words| words.iter().fold(0u32, |a, &b| a.rotate_left(5) ^ b))
        .collect();
    let changed_a_indices: Vec<usize> = output[1]
        .iter()
        .zip(&typed_a)
        .enumerate()
        .filter_map(|(index, (actual, initial))| (actual != initial).then_some(index))
        .collect();
    let changed_a = changed_a_indices.len();
    let changed_b = output[2]
        .iter()
        .zip(&typed_b)
        .filter(|(actual, initial)| actual != initial)
        .count();
    let nonzero_a = output[1].iter().filter(|&&word| word != 0).count();
    let nonzero_b = output[2].iter().filter(|&&word| word != 0).count();
    let expected_changed_a: Vec<usize> = (0..256usize).map(|item| item * 4).collect();
    assert_eq!(
        changed_a_indices, expected_changed_a,
        "a 256-item input tile must update exactly the first component of each output element"
    );
    assert_eq!(
        changed_b, 0,
        "the synthetic B buffer is a read-only source in this case"
    );
    for item in 0..256usize {
        assert_eq!(
            output[1][item * 4],
            0x4000_0000,
            "typed output A item {item} must receive the nonzero 2.0 source value"
        );
        assert_eq!(
            &output[1][item * 4 + 1..item * 4 + 4],
            &[0x3f80_0000; 3],
            "typed output A item {item} must preserve the untouched channels"
        );
    }
    assert_eq!(
        &output[1][256 * 4..],
        &typed_a[256 * 4..],
        "typed output A elements outside the 256-item input tile must remain unchanged"
    );
    assert_eq!(output[2], typed_b, "typed output B must remain unchanged");
    eprintln!(
        "A1BF_DISPATCH_PASS: groups=32x1x1 outputs={:?} checksums={checksums:08x?} changed_a={changed_a} changed_a_indices={changed_a_indices:?} changed_b={changed_b} nonzero_a={nonzero_a} nonzero_b={nonzero_b} raw0={:#010x} raw_active={:?} device_removed=false",
        output.iter().map(Vec::len).collect::<Vec<_>>(),
        output[0][0],
        (0..32usize)
            .map(|group| output[0][group * 8])
            .collect::<Vec<_>>()
    );
    assert!(
        changed_a > 0 || changed_b > 0,
        "synthetic A1BF dispatch must exercise typed UAV writes"
    );
}

/// AMD's 32..64 wave hardware should execute the captured logical wave64
/// natively. This is a PSO acceptance test; NVIDIA pair-sync must stay off.
#[test]
#[ignore = "explicit captured shader and AMD native-wave64 hardware acceptance"]
fn captured_a1bf_wave64_cs256_creates_native_amd_pipeline() {
    let path = std::env::var_os("SCARLETT_A1BF_CAPTURE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(
            r"C:\Games\GTA6.Xbox.v1.0.2.1\work\stage4-shader-save-a1bf-20261201\a1bf269d5b19f025.compute.cdxil"
        ));
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("required A1BF capture {}: {error}", path.display()));
    let container = Container::parse(&bytes).expect("A1BF container must parse");
    assert_eq!(container.digest, A1BF_CAPTURE_DIGEST);
    let host = amd_wave64_host();
    unsafe {
        std::env::remove_var("SCARLETT_WAVE_WIDE");
        std::env::remove_var("SCARLETT_WAVE_WIDE_DENY_HASH");
        std::env::set_var("SCARLETT_GROUP_SYNC", "2");
        std::env::set_var("SCARLETT_WAVE_WHY", "1");
    }
    let mut translated = super::translate(&bytes)
        .expect("A1BF must translate to native wave64 on AMD 32..64 hardware");
    assert_eq!(translated.stage, HwStage::Cs);
    let validator_path = Validator::default_path();
    let mut validator = Validator::load(validator_path.as_deref())
        .unwrap_or_else(|error| panic!("required DXIL validator {:?}: {error}", validator_path));
    validator
        .validate(&mut translated.dxil)
        .expect("AMD native-wave64 DXIL must validate");
    let (root, pipeline) = host
        .compute_pipeline(&translated)
        .expect("A1BF native-wave64 shader must create an AMD compute PSO");
    let dummy_cbv = [0u32; 64];
    let mut cbv = vec![0u32; 16 * 1024];
    cbv[604] = 1;
    cbv[605] = 1;
    let raw = {
        let mut data = vec![0u32; 256];
        data[0] = 256;
        data
    };
    let typed_a = vec![0x3f80_0000u32; 8160 * 4];
    let typed_b = vec![0x4000_0000u32; 8160 * 4];
    let mut views = Vec::with_capacity(259);
    for _ in 0..101 {
        views.push(View::Cbv(&dummy_cbv));
    }
    views.push(View::Cbv(&cbv));
    for _ in 102..256 {
        views.push(View::Cbv(&dummy_cbv));
    }
    views.push(View::RawUavData(&raw));
    views.push(View::TypedUav {
        data: &typed_a,
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        elem_bytes: 16,
    });
    views.push(View::TypedUav {
        data: &typed_b,
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        elem_bytes: 16,
    });
    let repeats = 64;
    super::host::DISPATCH_REPEAT.set(repeats);
    let started = std::time::Instant::now();
    let output = host
        .dispatch(
            &root,
            &pipeline,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0, 0, 0, 0, 0, 8192, 0, 0]))],
                views: &views,
                samplers: &[],
                groups: [32, 1, 1],
            },
        )
        .expect("A1BF native-wave64 AMD dispatch must complete");
    let elapsed = started.elapsed();
    super::host::DISPATCH_REPEAT.set(1);
    let gpu = super::host::LAST_GPU_TIMING
        .with(|last| last.get())
        .expect("D3D12 GPU timestamp queries must be available on AMD");
    assert_eq!(output[0], raw);
    assert_eq!(
        output[1],
        {
            let mut expected = typed_a.clone();
            for item in 0..256usize {
                expected[item * 4] = 0x4000_0000;
            }
            expected
        },
        "AMD native wave64 must produce the same 256 typed UAV writes as NVIDIA"
    );
    assert_eq!(output[2], typed_b);
    unsafe { host.device.GetDeviceRemovedReason() }
        .expect("AMD device remains valid after A1BF dispatch");
    eprintln!(
        "A1BF_AMD_DISPATCH_PASS: native_wave64=true host_max_wave=64 pair_sync=false dxil_validation=true native_pso=true groups=32x1x1 dispatches={repeats} host_end_to_end_ms={:.3} gpu_ms={:.3} average_gpu_us={:.2} gpu_ticks={} gpu_frequency_hz={} changed_a=256 changed_b=0 device_removed=false",
        elapsed.as_secs_f64() * 1000.0,
        gpu.elapsed_ns as f64 / 1_000_000.0,
        gpu.elapsed_ns as f64 / 1_000.0 / f64::from(repeats),
        gpu.ticks,
        gpu.frequency_hz
    );
}


/// Both captured 16x16 kernels rejected in the 9.9.28 GTX gameplay run.
/// Their real resource bindings are not part of the capture: validate and
/// create native PSOs, but never execute with invented descriptor tables.
#[test]
#[ignore = "requires two local game shader captures, Agility SDK and NVIDIA hardware"]
fn captured_constant_table_wave64_kernels_create_nvidia_pipelines() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::PCSTR;
    let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).unwrap();
        let factory: ID3D12DeviceFactory = config.unwrap().CreateDeviceFactory(version,PCSTR(path.as_ptr().cast())).unwrap();
        factory.ApplyToGlobalState().unwrap();
    }
    let dir = std::path::PathBuf::from(std::env::var_os("SCARLETT_WAVE64_CAPTURE_DIR").unwrap());
    let host = nvidia_wave32_host();
    for digest in [
        "23d507cbb6a22e869a99f3b549d422f2b44c3ab1aa7265406399784735cce367",
        "b0095eb50222e808880d4fadf70b8e402326c4b68e6110c51a67c0e0c1ad1322",
    ] {
        let key = &digest[..16];
        let bytes = std::fs::read(dir.join(format!("{key}.cdxil"))).expect("captured original program");
        assert_eq!(blake3::hash(&bytes).to_hex().as_str(), digest);
        let c = Container::parse(&bytes).unwrap();
        let p = c.part(FourCC::DXIL).or_else(||c.part(FourCC::ACCC)).unwrap();
        let native = crate::native_programs(p.data).unwrap().into_iter()
            .find(|p|p.stage==HwStage::Cs).unwrap();
        assert!(native.wave64);
        assert!(matches!(native.io,StageIo::Cs(cs) if cs.threads==[16,16,1]));
        let began = std::time::Instant::now();
        let mut shader = with_host_wave32(||super::translate(&bytes))
            .unwrap_or_else(|e|panic!("{key} exact translation: {e}"));
        let translation_ms=began.elapsed().as_millis();
        let mut validator=Validator::load(Validator::default_path().as_deref()).expect("DXIL validator");
        validator.validate(&mut shader.dxil).unwrap_or_else(|e|panic!("{key} DXIL validation: {e}"));
        let began=std::time::Instant::now();
        let (_root,_pso)=host.compute_pipeline(&shader).unwrap_or_else(|e|panic!("{key} PSO: {e}"));
        unsafe {host.device.GetDeviceRemovedReason()}.unwrap();
        println!("PC_CONSTANT_TABLE_WAVE64 PASS hash={key} threads=256 translation_ms={translation_ms} pso_ms={} dxil_bytes={} target_dispatch=false",began.elapsed().as_millis(),shader.dxil.len());
    }
}
