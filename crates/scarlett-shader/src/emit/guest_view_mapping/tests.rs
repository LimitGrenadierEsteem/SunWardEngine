use super::*;

fn with_mapping<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MAPPING_HERE.set(self.0);
        }
    }
    let _restore = Restore(MAPPING_HERE.replace(Some(enabled)));
    f()
}

/// A compact instance of the production root/middle/page ABI. Empty
/// branches share null blocks; populated pages keep the count sentinel null.
/// The corruption case below uses a full arena, as the production bounds
/// contract requires, rather than relying on this compact test allocation.
#[cfg(windows)]
fn paged_mapping(count: u32, null: u32, entries: &[(u32, u32)]) -> Vec<u32> {
    paged_mapping_at(count, null, entries, 0)
}

#[cfg(windows)]
fn paged_mapping_at(count: u32, null: u32, entries: &[(u32, u32)], root: u32) -> Vec<u32> {
    assert!(count <= GUEST_VIEW_MAPPING_LIMIT);
    assert!(root <= GUEST_VIEW_MAPPING_DIRECTORY_BYTES - GUEST_VIEW_MAPPING_ROOT_BYTES);
    assert_eq!(root % GUEST_VIEW_MAPPING_ROOT_BYTES, 0);
    let page_words = GUEST_VIEW_MAPPING_PAGE_ENTRIES as usize;
    let middle_words = GUEST_VIEW_MAPPING_MIDDLE_ENTRIES as usize;
    let groups = (count >> (GUEST_VIEW_MAPPING_PAGE_SHIFT + GUEST_VIEW_MAPPING_MIDDLE_SHIFT)) as usize + 1;
    let directory_words = GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS as usize + groups;
    assert!(directory_words * 4 <= GUEST_VIEW_MAPPING_ROOT_BYTES as usize);
    // The test buffer begins at the root SRV. Its pointer words retain the
    // absolute arena addresses, including when that root is near 4 MiB.
    let first_page = ((GUEST_VIEW_MAPPING_DIRECTORY_BYTES - root) / 4) as usize;
    let mut mapping = vec![0; first_page];
    mapping[0] = count;
    mapping[1] = root;
    let null_page = GUEST_VIEW_MAPPING_DIRECTORY_BYTES;
    mapping.resize(first_page + page_words, null);
    let null_middle = root + mapping.len() as u32 * 4;
    mapping.resize(mapping.len() + middle_words, null_page);
    mapping[GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS as usize..directory_words].fill(null_middle);
    let mut middles = std::collections::BTreeMap::new();
    let mut pages = std::collections::BTreeMap::new();
    for &(guest, physical) in entries {
        assert!(guest < count);
        let page = (guest >> GUEST_VIEW_MAPPING_PAGE_SHIFT) as usize;
        let group = page / middle_words;
        let middle = *middles.entry(group).or_insert_with(|| {
            let start = mapping.len();
            mapping[group + GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS as usize] = root + (start * 4) as u32;
            mapping.resize(start + middle_words, null_page);
            start
        });
        let start = *pages.entry(page).or_insert_with(|| {
            let start = mapping.len();
            mapping[middle + page % middle_words] = root + (start * 4) as u32;
            mapping.resize(start + page_words, null);
            start
        });
        mapping[start + (guest as usize & (page_words - 1))] = physical;
    }
    mapping
}

#[test]
fn guest_mapping_hierarchy_bounds_include_maximum_count_sentinel_and_corrupt_pointers() {
    let counts = [0, 1, 255, 256, 65_535, 65_536, 1_245_184, GUEST_VIEW_MAPPING_LIMIT, u32::MAX];
    let indices = [0, 255, 256, 65_535, 65_536, 999_999, 1_000_000, 1_245_184,
        GUEST_VIEW_MAPPING_LIMIT - 1, GUEST_VIEW_MAPPING_LIMIT, u32::MAX];
    for count in counts {
        for index in indices {
            let index = index.min(count.min(GUEST_VIEW_MAPPING_LIMIT));
            let page = index >> GUEST_VIEW_MAPPING_PAGE_SHIFT;
            let top = page >> GUEST_VIEW_MAPPING_MIDDLE_SHIFT;
            assert!((top + GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS) * 4 + 4 <= GUEST_VIEW_MAPPING_ROOT_BYTES);
            assert!((page & (GUEST_VIEW_MAPPING_MIDDLE_ENTRIES - 1)) * 4 + 4 <= GUEST_VIEW_MAPPING_MIDDLE_BYTES);
            assert!((index & (GUEST_VIEW_MAPPING_PAGE_ENTRIES - 1)) * 4 + 4 <= GUEST_VIEW_MAPPING_PAGE_BYTES);
        }
    }
    assert_eq!(GUEST_VIEW_MAPPING_MIDDLE_BYTES, GUEST_VIEW_MAPPING_PAGE_BYTES);
    // The real root allocation is trusted; all words read from it may be
    // corrupt. Check underflow, oversized and misaligned pointer words at
    // the earliest/latest real roots and at both ends of a block.
    for actual_root in [0, 256, 1 << 20, GUEST_VIEW_MAPPING_DIRECTORY_BYTES - GUEST_VIEW_MAPPING_ROOT_BYTES] {
        for header in [0, 3, actual_root, GUEST_VIEW_MAPPING_DIRECTORY_BYTES, u32::MAX] {
            for pointer in [0u32, 1, 3, actual_root.saturating_sub(1),
                GUEST_VIEW_MAPPING_DIRECTORY_BYTES, GUEST_VIEW_MAPPING_DATA_END - 1, u32::MAX] {
                let relative = pointer.wrapping_sub(header.min(GUEST_VIEW_MAPPING_DIRECTORY_BYTES))
                    .min(GUEST_VIEW_MAPPING_MAX_PAGE_OFFSET) & !3;
                for entry in [0, GUEST_VIEW_MAPPING_PAGE_BYTES - 4] {
                    let absolute = actual_root.checked_add(relative).unwrap().checked_add(entry).unwrap();
                    assert_eq!(absolute % 4, 0);
                    assert!(absolute.checked_add(4).unwrap() <= GUEST_VIEW_MAPPING_ARENA_BYTES);
                }
            }
        }
    }
}

#[test]
fn guest_mapping_policy_is_device_level_and_cache_distinct() {
    for (limit, expected) in [
        (0, false),
        (999_999, true),
        (2_097_151, false),
        (4_194_303, false),
    ] {
        assert_eq!(enabled_for_limit(limit), expected, "null slot {limit}");
    }
    let plain = with_mapping(false, super::super::translation_fingerprint);
    let mapped = with_mapping(true, super::super::translation_fingerprint);
    assert_ne!(plain, mapped);
    assert_eq!(
        plain,
        with_mapping(false, super::super::translation_fingerprint)
    );
}

/// A synthetic guest waterfall shader exercises scalar descriptor loads,
/// fetched per-lane addresses, and control-flow joins. Merely checking a
/// standalone mapping probe would not catch a missing lowering hook.
fn lower_waterfall(root: crate::native::RootType) -> super::super::lower::Lowered {
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};
    let table = |user_data: u8, root| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: user_data,
    };
    let range = |kind, table_offset_dwords, dwords, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot: user_data,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![table(0, root), table(1, RootType::Table)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Uav, 16, 4, 0),
            range(ResourceType::Sampler, 0, 4, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [32, 1, 1],
        }),
        code: crate::resource::tests::WATERFALL_JOINED_MIXED_WAVE32
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    super::super::lower::lower(&super::super::lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .unwrap()
}

#[test]
fn guest_heap_mapping_preserves_nonuniform_choices_and_bypasses_physical_tables() {
    use crate::native::RootType;
    let mapped = with_mapping(true, || lower_waterfall(RootType::ResourceHeap));
    assert!(mapped.root_srvs.contains(&GUEST_VIEW_MAPPING_SLOT));
    assert_eq!(mapped.nonuniform_handles, 1);

    let direct = with_mapping(false, || lower_waterfall(RootType::ResourceHeap));
    assert!(!direct.root_srvs.contains(&GUEST_VIEW_MAPPING_SLOT));
    assert_eq!(direct.nonuniform_handles, mapped.nonuniform_handles);
    // The guest waterfall contains first-lane reads. Its required wave
    // behavior belongs to the guest program; remapping must preserve it.
    assert_eq!(mapped.wave_ops, direct.wave_ops);
    assert_eq!(mapped.wave_size, direct.wave_size);

    let table = with_mapping(true, || lower_waterfall(RootType::Table));
    assert!(!table.root_srvs.contains(&GUEST_VIEW_MAPPING_SLOT));
    assert_eq!(table.nonuniform_handles, mapped.nonuniform_handles);
    assert_eq!(table.wave_ops, direct.wave_ops);
    assert_eq!(table.wave_size, direct.wave_size);
}

#[cfg(windows)]
fn run_mapping_cases(indices: &[u32], cases: &[(Vec<u32>, Vec<u32>)]) {
    use super::super::host::{Dispatch, Host, Root, View};
    use super::super::{HostShader, validator};
    use crate::native::HwStage;

    const NULL: u32 = 999_999;
    let shader = HostShader {
        stage: HwStage::Cs, dxil: probe_indices(NULL, false, indices),
        user_data: Vec::new(), samplers: Vec::new(), static_samplers: Vec::new(),
        root_cbvs: Vec::new(), root_srvs: vec![GUEST_VIEW_MAPPING_SLOT],
        root_uavs: Vec::new(), root_indexed_views: Vec::new(),
    };
    if let Ok(mut validator) =
        validator::Validator::load(validator::Validator::default_path().as_deref())
    {
        validator
            .validate(&mut shader.dxil.clone())
            .expect("mapping DXIL validates");
    }
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (name, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(error) => {
                eprintln!("no {name} SM6.6 device: {error}");
                continue;
            }
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("mapping probe pipeline");
        for (mapping, expected) in cases {
            assert_eq!(expected.len(), indices.len());
            let actual = host.dispatch(&root, &pso, &Dispatch {
                roots: vec![
                    (0, Root::Constants(vec![0])),
                    (1, Root::View { srv: true, data: mapping.clone() }),
                ],
                views: &[View::RawUav(indices.len() as u32)], samplers: &[], groups: [1, 1, 1],
            }).unwrap_or_else(|e| panic!("{name} mapping probe failed: {e}"));
            assert_eq!(actual[0], *expected, "{name}, guest count {}", mapping[0]);
        }
        ran += 1;
    }
    assert!(
        ran > 0,
        "neither hardware nor WARP SM6.6 device was available"
    );
}

#[cfg(windows)]
#[test]
fn guest_mapping_gpu_bounds_cover_million_boundary_and_invalid_indices() {
    const COUNT: u32 = 1_245_184;
    const NULL: u32 = 999_999;
    let entries = [
        (0, 17), (737_855, 23), (999_999, 31), (1_000_000, 47),
        (COUNT - 1, 99),
        (12_345, u32::MAX), // Invalid physical map word is bounded too.
    ];
    let expected = vec![17, 23, 31, 47, 99, NULL, NULL, NULL];
    let mut cases = vec![
        (paged_mapping(COUNT, NULL, &entries), expected.clone()),
        (paged_mapping_at(COUNT, NULL, &entries,
            GUEST_VIEW_MAPPING_DIRECTORY_BYTES - GUEST_VIEW_MAPPING_ROOT_BYTES), expected),
        (paged_mapping(0, NULL, &[]), vec![NULL; 8]),
        (paged_mapping(1, NULL, &[(0, 73)]), vec![73, NULL, NULL, NULL, NULL, NULL, NULL, NULL]),
        (paged_mapping(GUEST_VIEW_MAPPING_LIMIT, NULL, &[(0, 83)]), vec![83, NULL, NULL, NULL, NULL, NULL, NULL, NULL]),
    ];
    for root_header in [0, u32::MAX] {
        // Full resource bounds are required when pointer words are corrupt.
        // Exercise both relative-subtraction underflow and byte alignment,
        // then a corrupt pointer at the middle level and a bad map value.
        let mut corrupt = vec![NULL; (GUEST_VIEW_MAPPING_ARENA_BYTES / 4) as usize];
        corrupt[0] = u32::MAX;
        corrupt[1] = root_header;
        let tops = (GUEST_VIEW_MAPPING_LIMIT >>
            (GUEST_VIEW_MAPPING_PAGE_SHIFT + GUEST_VIEW_MAPPING_MIDDLE_SHIFT)) as usize + 1;
        corrupt[2..2 + tops].fill(u32::MAX);
        corrupt[2] = 3;
        let last = (GUEST_VIEW_MAPPING_MAX_PAGE_OFFSET / 4) as usize;
        corrupt[last..last + GUEST_VIEW_MAPPING_PAGE_ENTRIES as usize].fill(u32::MAX);
        cases.push((corrupt, vec![NULL; 8]));
    }
    run_mapping_cases(&PROBE_INDICES, &cases);
}

#[cfg(windows)]
#[test]
fn guest_mapping_gpu_crosses_leaf_middle_and_maximum_sentinel_boundaries() {
    const NULL: u32 = 999_999;
    let indices = [0, 255, 256, 65_535, 65_536,
        GUEST_VIEW_MAPPING_LIMIT - 1, GUEST_VIEW_MAPPING_LIMIT, u32::MAX];
    let entries = [(0, 11), (255, 13), (256, 17), (65_535, 19),
        (65_536, 23), (GUEST_VIEW_MAPPING_LIMIT - 1, 29)];
    let expected = vec![11, 13, 17, 19, 23, 29, NULL, NULL];
    let cases = [
        (paged_mapping(GUEST_VIEW_MAPPING_LIMIT, NULL, &entries), expected.clone()),
        (paged_mapping_at(GUEST_VIEW_MAPPING_LIMIT, NULL, &entries, 1 << 20), expected),
        (paged_mapping(256, NULL, &entries[..2]), vec![11, 13, NULL, NULL, NULL, NULL, NULL, NULL]),
        (paged_mapping(65_536, NULL, &entries[..4]), vec![11, 13, 17, 19, NULL, NULL, NULL, NULL]),
    ];
    run_mapping_cases(&indices, &cases);
}

#[cfg(windows)]
fn translated_guest_buffer_fixture(indexed: bool) -> super::super::HostShader {
    translated_guest_buffer_fixture_mode(indexed, false)
}

#[cfg(windows)]
fn translated_guest_buffer_fixture_mode(indexed: bool, indexed_format: bool) -> super::super::HostShader {
    translated_guest_buffer_fixture_kind(indexed, indexed_format, false)
}

#[cfg(windows)]
fn translated_guest_buffer_fixture_kind(indexed: bool, indexed_format: bool, rgb32: bool) -> super::super::HostShader {
    translated_guest_buffer_fixture_vector(indexed, indexed_format, rgb32, false)
}

#[cfg(windows)]
fn translated_guest_buffer_fixture_vector(indexed: bool, indexed_format: bool, rgb32: bool, typed_store: bool) -> super::super::HostShader {
    use super::super::{HostShader, SLOT_STRIDES, lower};
    use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    use crate::{io, ir, resource, structure};

    // Guest GFX10: pick the SRV at s0 and UAV at s1 from ResourceHeap;
    // scalar-load a dword through the first and store it through the second.
    let mut words: Vec<u32> = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0x8F07_8501, // s_lshl_b32 s7, s1, 5
        0xF408_0202,
        6 << 25, // s_load_dwordx4 s[8:11], s[4:5], s6
        0xF408_0302,
        7 << 25, // s_load_dwordx4 s[12:15], s[4:5], s7
        0xF420_0404,
        0xFA00_0000, // s_buffer_load_dword s16, s[8:11], null
        0x7E00_0210, // v_mov_b32 v0, s16
        0xE070_0000,
        0x8003_0000, // buffer_store_dword v0, off, s[12:15], 0
        0xBF81_0000, // s_endpgm
    ];
    if indexed {
        words[10] = 0xE070_2000; // buffer_store_dword idxen
        words[11] = 0x8003_0001; // vaddr v1, data v0, s[12:15]
        words.insert(10, 0x7E02_0202); // v_mov_b32 v1, s2
    }
    if indexed_format {
        assert!(!indexed);
        // v_mov_b32 v1, s2; tbuffer_load_format_x v0, v1, s[8:11], 0
        // idxen, explicit GFX10 32_UINT (20), then store into the UAV.
        words.splice(7..10, [0x7E02_0202, (0x3A << 26) | (20 << 19) | (1 << 13), 0x8002_0001]);
    }
    if rgb32 {
        assert!(!indexed && !indexed_format);
        // v4 is the element index. Load all four typed channels, including
        // the missing RGB32 alpha channel, then write the result as raw bits.
        words.splice(7..12, [
            0x7E08_0202,
            (0x38 << 26) | (3 << 18) | (1 << 13),
            0x8002_0004,
            (0x38 << 26) | if typed_store { (7 << 18) | (1 << 13) } else { 0x1E << 18 },
            if typed_store { 0x8003_0004 } else { 0x8003_0000 },
        ]);
    }
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let lowered = with_mapping(true, || {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    })
    .unwrap();
    assert!(lowered.root_srvs.contains(&GUEST_VIEW_MAPPING_SLOT));
    assert!(lowered.root_srvs.contains(&SLOT_STRIDES));
    HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
    }
}

#[cfg(windows)]
#[test]
fn guest_mapping_gpu_reads_actual_high_guest_descriptor() {
    use super::super::host::{Dispatch, Host, Root, Stride, View};
    use super::super::SLOT_STRIDES;
    use crate::native::RootType;
    let shader = translated_guest_buffer_fixture(false);
    const COUNT: usize = 1_245_184;
    const SOURCE: u32 = COUNT as u32 - 1;
    const TARGET: u32 = 1_000_000;
    const VALUE: u32 = 0x1234_abcd;
    let mapping = paged_mapping(COUNT as u32, 2, &[(SOURCE, 0), (TARGET, 1)]);
    let mut userdata = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        userdata[u.index as usize] = match (u.root, u.dword) {
            (RootType::Constants, 0) => SOURCE,
            (RootType::Constants, 1) => TARGET,
            (RootType::Constants, _) => 0,
            other => panic!("unexpected user data {other:?}"),
        };
    }
    let mut root_srvs = shader.root_srvs.clone();
    root_srvs.sort_unstable();
    let mut roots = vec![(0, Root::Constants(userdata))];
    roots.extend(root_srvs.into_iter().enumerate().map(|(i, slot)| {
        let data = match slot {
            GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
            SLOT_STRIDES => vec![1, 1, 0],
            other => panic!("unexpected root SRV {other}"),
        };
        (i as u32 + 1, Root::View { srv: true, data })
    }));
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (name, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(error) => {
                eprintln!("no {name} SM6.6 device: {error}");
                continue;
            }
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .expect("translated high-guest pipeline");
        let actual = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: roots.clone(),
                    views: &[
                        View::Buffer {
                            data: &[VALUE],
                            stride: Stride::Raw,
                        },
                        View::RawUav(1),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{name} translated high-guest dispatch failed: {e}"));
        assert_eq!(
            actual[0],
            [VALUE],
            "{name}: guest indices > 1M use two physical views"
        );
        ran += 1;
    }
    assert!(
        ran > 0,
        "neither hardware nor WARP SM6.6 device was available"
    );
}

#[cfg(windows)]
#[test]
#[ignore = "requires an explicit app-local D3D12 SDK and physical GPU"]
fn native_guest_extent_hardware() {
    use super::super::{SLOT_STRIDES, SLOT_EXTENT_BASE, set_native_view_extents, set_raw_views, set_view_heap_limit};
    use super::super::host::{Dispatch, Host, Root, Stride, View};
    use crate::native::RootType;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::PCSTR;
    let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).unwrap();
        let factory: ID3D12DeviceFactory = config.unwrap()
            .CreateDeviceFactory(version, PCSTR(path.as_ptr().cast())).unwrap();
        factory.ApplyToGlobalState().unwrap();
    }
    // Run alone: this test changes process-wide translator policy.
    let null = super::super::GUEST_VIEW_NULL_BANK_COUNT + 2;
    set_view_heap_limit(null);
    set_raw_views(0);
    set_native_view_extents(true);
    assert!(super::super::native_view_extents());
    let shader = translated_guest_buffer_fixture(false);
    let host = Host::new(false).expect("physical D3D12 device");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("native guest extent pipeline");
    const COUNT: u32 = 1_245_184;
    const SOURCE: u32 = COUNT - 1;
    const TARGET: u32 = 1_000_000;
    let data_a = [0x1122_3344, 0x2233_4455, 0x3344_5566, 0x4455_6677];
    let data_b = [0x99AA_BBCC, 0xAABB_CCDD, 0xBBCC_DDEE, 0xCCDD_EEFF];
    let initial = [0x1234_5678, 41, 81, 0xDEAD_BEEF];
    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        constants[u.index as usize] = match (u.root, u.dword) {
            (RootType::Constants, 0) => SOURCE,
            (RootType::Constants, 1) => TARGET,
            (RootType::Constants, _) => 0,
            other => panic!("unexpected user data {other:?}"),
        };
    }
    // The same guest may refer to different physical slots in retained
    // mappings. Their extent records coexist in the same bound table.
    for (physical, source_extent, target_extent, write) in [
        (0, [4, 4], [4, 4], Some((1usize, data_a[1]))),
        (2, [8, 4], [4, 4], Some((1, data_b[2]))),
        (0, [4, 3], [4, 4], Some((1, 0))),
        (0, [4, 4], [4, 3], None),
        (0, [4, 4], [12, 4], Some((3, data_a[1]))),
        (0, [16, 4], [4, 4], Some((1, 0))),
    ] {
        let mapping = paged_mapping(COUNT, null, &[(SOURCE, physical), (TARGET, 1)]);
        let base = SLOT_EXTENT_BASE as usize / 4;
        let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
        metadata[..3].fill(1);
        metadata[base..base+2].copy_from_slice(&[4, 4]);
        metadata[base+4..base+6].copy_from_slice(&[8, 4]);
        let at = base + physical as usize * 2;
        metadata[at..at+2].copy_from_slice(&source_extent);
        metadata[base+2..base+4].copy_from_slice(&target_extent);
        let mut slots = shader.root_srvs.clone();
        slots.sort_unstable();
        let mut roots = vec![(0, Root::Constants(constants.clone()))];
        roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
            let data = match slot {
                GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                SLOT_STRIDES => metadata.clone(),
                other => panic!("unexpected root SRV {other}"),
            };
            (i as u32 + 1, Root::View { srv: true, data })
        }));
        let views = [
            View::Buffer { data: &data_a, stride: Stride::Raw },
            View::RawUavData(&initial),
            View::Buffer { data: &data_b, stride: Stride::Raw },
        ];
        let out = host.dispatch(&root, &pipeline, &Dispatch {
            roots, views: &views, samplers: &[], groups: [1, 1, 1],
        }).expect("translated native guest extent dispatch");
        let mut expected = initial;
        if let Some((at, word)) = write { expected[at] = word; }
        assert_eq!(out[0], expected, "slot={physical}, src={source_extent:?}, dst={target_extent:?}");
    }
    println!("PC_TRANSLATED_GUEST_EXTENT PASS: 6 translated bindless dispatches on physical slots");

    // The logical structured view starts 8 bytes into the physical RAW
    // descriptor, has two 24-byte elements, and cannot wrap on index*stride.
    let shader = translated_guest_buffer_fixture(true);
    let (root, pipeline) = host.compute_pipeline(&shader).expect("structured extent pipeline");
    let mapping = paged_mapping(COUNT, null, &[(SOURCE, 0), (TARGET, 1)]);
    let base = SLOT_EXTENT_BASE as usize / 4;
    let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
    metadata[0] = 1;
    metadata[1] = 24;
    metadata[base..base+2].copy_from_slice(&[4, 4]);
    metadata[base+2..base+4].copy_from_slice(&[8, 48]);
    let initial = [0xA5A5_5A5A; 16];
    for (element, write) in [
        (0u32, Some(2usize)),
        (1, Some(8)),
        (2, None),
        (0x2000_0000, None),
        (u32::MAX, None),
    ] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            constants[u.index as usize] = match (u.root, u.dword) {
                (RootType::Constants, 0) => SOURCE,
                (RootType::Constants, 1) => TARGET,
                (RootType::Constants, 2) => element,
                (RootType::Constants, _) => 0,
                other => panic!("unexpected root {other:?}"),
            };
        }
        let mut slots = shader.root_srvs.clone();
        slots.sort_unstable();
        let mut roots = vec![(0, Root::Constants(constants))];
        roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
            let data = match slot {
                GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                SLOT_STRIDES => metadata.clone(),
                other => panic!("unexpected root SRV {other}"),
            };
            (i as u32 + 1, Root::View { srv: true, data })
        }));
        let views = [
            View::Buffer { data: &data_a, stride: Stride::Raw },
            View::RawUavData(&initial),
        ];
        let out = host.dispatch(&root, &pipeline, &Dispatch {
            roots, views: &views, samplers: &[], groups: [1, 1, 1],
        }).expect("translated structured extent dispatch");
        let mut expected = initial;
        if let Some(at) = write { expected[at] = data_a[1]; }
        assert_eq!(out[0], expected, "element={element:#x}");
    }
    println!("PC_TRANSLATED_STRUCTURED_EXTENT PASS: 5 dispatches including index multiplication overflow");

    // Explicit 32_UINT conversion, with 12-byte logical stride, a 4-byte
    // alignment prefix and two elements. Padding and overflow must never
    // become valid source accesses.
    let shader = translated_guest_buffer_fixture_mode(false, true);
    let (root, pipeline) = host.compute_pipeline(&shader).expect("indexed format extent pipeline");
    let source = [0xDEAD_BEEF, 0x1122_3344, 0xA1, 0xA2,
                  0x5566_7788, 0xB1, 0xB2, 0xC0];
    let initial = [0xA5A5_5A5A; 4];
    let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
    metadata[0] = 12;
    metadata[1] = 1;
    metadata[base..base+2].copy_from_slice(&[4, 24]);
    metadata[base+2..base+4].copy_from_slice(&[4, 4]);
    for (element, expected) in [(0u32, source[1]), (1, source[4]), (2, 0), (0x4000_0000, 0), (u32::MAX, 0)] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            constants[u.index as usize] = match (u.root, u.dword) {
                (RootType::Constants, 0) => SOURCE,
                (RootType::Constants, 1) => TARGET,
                (RootType::Constants, 2) => element,
                (RootType::Constants, _) => 0,
                other => panic!("unexpected root {other:?}"),
            };
        }
        let mut slots = shader.root_srvs.clone();
        slots.sort_unstable();
        let mut roots = vec![(0, Root::Constants(constants))];
        roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
            let data = match slot {
                GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                SLOT_STRIDES => metadata.clone(),
                other => panic!("unexpected root SRV {other}"),
            };
            (i as u32 + 1, Root::View { srv: true, data })
        }));
        let views = [
            View::Buffer { data: &source, stride: Stride::Raw },
            View::RawUavData(&initial),
        ];
        let out = host.dispatch(&root, &pipeline, &Dispatch {
            roots, views: &views, samplers: &[], groups: [1, 1, 1],
        }).expect("indexed formatted load dispatch");
        let mut want = initial;
        want[1] = expected;
        assert_eq!(out[0], want, "indexed format element={element:#x}");
    }
    println!("PC_TRANSLATED_INDEXED_FORMAT_EXTENT PASS: 5 dispatches including stride, bounds and overflow");
}

#[cfg(windows)]
#[test]
#[ignore = "requires an explicit app-local D3D12 SDK and physical GPU"]
fn native_rgb32_raw_srv_hardware() {
    use super::super::{SLOT_STRIDES, SLOT_EXTENT_BASE, SLOT_RGB32_RAW, SLOT_RGB32_INTEGER,
        VIEW_INTEGER, VIEW_SIGNED, set_native_view_extents, set_raw_views, set_view_heap_limit};
    use super::super::host::{Dispatch, Host, Root, Stride, View};
    use crate::native::RootType;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32_UINT, DXGI_FORMAT_R32G32B32_SINT,
    };
    use windows::core::PCSTR;
    let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).unwrap();
        let factory: ID3D12DeviceFactory = config.unwrap()
            .CreateDeviceFactory(version, PCSTR(path.as_ptr().cast())).unwrap();
        factory.ApplyToGlobalState().unwrap();
    }
    let null = super::super::GUEST_VIEW_NULL_BANK_COUNT + 2;
    set_view_heap_limit(null);
    set_raw_views(0);
    set_native_view_extents(true);
    assert!(super::super::native_view_extents());
    let shader = translated_guest_buffer_fixture_kind(false, false, true);
    let host = Host::new(false).expect("physical D3D12 device");
    let (root, pipeline) = host.compute_pipeline(&shader).expect("native RGB32 SRV pipeline");
    const COUNT: u32 = 1_245_184;
    const SOURCE: u32 = COUNT - 1;
    const TARGET: u32 = 1_000_000;
    let mapping = paged_mapping(COUNT, null, &[(SOURCE, 0), (TARGET, 1)]);
    let base = SLOT_EXTENT_BASE as usize / 4;
    let mut ran = 0;
    for (format, kind, alpha, data) in [
        (DXGI_FORMAT_R32G32B32_FLOAT, 0, 1.0f32.to_bits(),
            [0x3f80_0000, 0xc000_0000, 0x4040_0000, 0x4080_0000, 0x40a0_0000, 0x40c0_0000]),
        (DXGI_FORMAT_R32G32B32_UINT, VIEW_INTEGER, 1,
            [0xdead_beef, 0x1234_5678, 0x8000_0000, 5, 6, 7]),
        (DXGI_FORMAT_R32G32B32_SINT, VIEW_INTEGER | VIEW_SIGNED, 1,
            [0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 0xffff_fffe, 2, 3]),
    ] {
        for bias in [0u32, 4, 8, 12] {
            let native_typed = bias == 0;
            let mut source = if native_typed { Vec::new() } else { vec![0xA5A5_5A5A; (bias / 4) as usize] };
            source.extend_from_slice(&data);
            if !native_typed { source.push(0xDEAD_BEEF); }
            let initial = [0xA5A5_5A5A; 4];
            let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
            metadata[0] = 12 | kind;
            metadata[1] = 1;
            let flags = if native_typed { 0 } else {
                SLOT_RGB32_RAW | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 }
            };
            metadata[base..base+2].copy_from_slice(&[flags | bias, 24]);
            metadata[base+2..base+4].copy_from_slice(&[0, 16]);
            for element in [0u32, 1, 2, 0x4000_0000, u32::MAX] {
                // Very large typed coordinates are covered by D3D12 itself;
                // the emulated case must prove no wrap into a valid element.
                let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
                for u in &shader.user_data {
                    constants[u.index as usize] = match (u.root, u.dword) {
                        (RootType::Constants, 0) => SOURCE,
                        (RootType::Constants, 1) => TARGET,
                        (RootType::Constants, 2) => element,
                        (RootType::Constants, _) => 0,
                        other => panic!("unexpected user data {other:?}"),
                    };
                }
                let mut slots = shader.root_srvs.clone();
                slots.sort_unstable();
                let mut roots = vec![(0, Root::Constants(constants))];
                roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
                    let data = match slot {
                        GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                        SLOT_STRIDES => metadata.clone(),
                        other => panic!("unexpected root SRV {other}"),
                    };
                    (i as u32 + 1, Root::View { srv: true, data })
                }));
                let views = [
                    View::Buffer { data: &source, stride: if native_typed {
                        Stride::Format(format, 12)
                    } else { Stride::Raw } },
                    View::RawUavData(&initial),
                ];
                let out = host.dispatch(&root, &pipeline, &Dispatch {
                    roots, views: &views, samplers: &[], groups: [1, 1, 1],
                }).expect("native RGB32 dispatch");
                let want = if element < 2 {
                    let n = 3 * element as usize;
                    [data[n], data[n+1], data[n+2], alpha]
                } else { [0, 0, 0, alpha] };
                assert_eq!(out[0], want, "format={format:?} bias={bias} element={element:#x}");
                ran += 1;
            }
        }
    }
    println!("PC_RGB32_RAW_SRV PASS: {ran} typed and raw-backed dispatches, all three numeric formats, bounds and overflow");

    // Exercise both the native typed view and its RAW fallback. The
    // writable fixture uses the same translated typed element store for
    // either target; compare all words including untouched prefix/suffix.
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_R32G32_SINT,
        DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_R32G32B32A32_SINT,
    };
    let store_shader = translated_guest_buffer_fixture_vector(false, false, true, true);
    let (store_root, store_pipeline) = host.compute_pipeline(&store_shader).expect("native vector32 typed store pipeline");
    let mut cases = 0;
    for (format, kind, channels) in [
        (DXGI_FORMAT_R32G32_FLOAT, 0, 2usize),
        (DXGI_FORMAT_R32G32_UINT, VIEW_INTEGER, 2),
        (DXGI_FORMAT_R32G32_SINT, VIEW_INTEGER | VIEW_SIGNED, 2),
        (DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 4),
        (DXGI_FORMAT_R32G32B32A32_UINT, VIEW_INTEGER, 4),
        (DXGI_FORMAT_R32G32B32A32_SINT, VIEW_INTEGER | VIEW_SIGNED, 4),
    ] {
        let data = if kind == 0 {
            vec![0x3f80_0000, 0xc000_0000, 0x4040_0000, 0x4080_0000,
                 0xbf80_0000, 0x40a0_0000, 0x40c0_0000, 0x40e0_0000]
        } else {
            vec![0xdead_beef, 0x8000_0000, 0x1234_5678, 0xffff_ffff, 1, 2, 3, 4]
        };
        let data = &data[..2 * channels];
        let unit = (channels * 4) as u32;
        let alpha = if kind & VIEW_INTEGER != 0 { 1 } else { 1.0f32.to_bits() };
        for bias in [0u32, 4, 8, 12] {
            let native_typed = bias == 0;
            let mut source = if native_typed { Vec::new() } else { vec![0xA5A5_5A5A; (bias / 4) as usize] };
            source.extend_from_slice(data);
            if !native_typed { source.push(0xDEAD_BEEF); }
            let flags = if native_typed { 0 } else {
                SLOT_RGB32_RAW | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 }
            };
            for element in [0u32, 1, 2, 0x4000_0000, u32::MAX] {
                for writing in [false, true] {
                    let shader = if writing { &store_shader } else { &shader };
                    let pipeline = if writing { &store_pipeline } else { &pipeline };
                    let root = if writing { &store_root } else { &root };
                    let initial = if writing {
                        vec![0xA5A5_5A5A; if native_typed { 2 * channels } else { (bias / 4) as usize + 2 * channels + 1 }]
                    } else { vec![0xA5A5_5A5A; 4] };
                    let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
                    metadata[0] = unit | kind;
                    metadata[1] = if writing { unit | kind } else { 1 };
                    metadata[base..base+2].copy_from_slice(&[flags | bias, 2 * unit]);
                    metadata[base+2..base+4].copy_from_slice(&if writing { [flags | bias, 2 * unit] } else { [0, 16] });
                    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
                    for u in &shader.user_data {
                        constants[u.index as usize] = match (u.root, u.dword) {
                            (RootType::Constants, 0) => SOURCE,
                            (RootType::Constants, 1) => TARGET,
                            (RootType::Constants, 2) => element,
                            (RootType::Constants, _) => 0,
                            other => panic!("unexpected user data {other:?}"),
                        };
                    }
                    let mut slots = shader.root_srvs.clone();
                    slots.sort_unstable();
                    let mut roots = vec![(0, Root::Constants(constants))];
                    roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
                        let data = match slot {
                            GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                            SLOT_STRIDES => metadata.clone(),
                            other => panic!("unexpected root SRV {other}"),
                        };
                        (i as u32 + 1, Root::View { srv: true, data })
                    }));
                    let views = [
                        View::Buffer { data: &source, stride: if native_typed { Stride::Format(format, unit) } else { Stride::Raw } },
                        if writing && native_typed {
                            View::TypedUav { data: &initial, format, elem_bytes: unit }
                        } else { View::RawUavData(&initial) },
                    ];
                    let out = host.dispatch(root, pipeline, &Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] })
                        .expect("native vector32 dispatch");
                    let mut want = initial.clone();
                    if writing {
                        if element < 2 {
                            let n = channels * element as usize;
                            let at = (bias / 4) as usize + n;
                            want[at..at + channels].copy_from_slice(&data[n..n + channels]);
                        }
                    } else {
                        want.fill(0);
                        if channels == 2 { want[3] = alpha; }
                        if element < 2 {
                            let n = channels * element as usize;
                            want[..channels].copy_from_slice(&data[n..n + channels]);
                        }
                    }
                    assert_eq!(out[0], want, "format={format:?} bias={bias} element={element:#x} write={writing}");
                    cases += 1;
                }
            }
        }
    }
    println!("PC_VECTOR32_RAW_VIEW PASS: {cases} typed/raw SRV and UAV store dispatches, bounds, overflow and preserved padding");

    use super::super::SLOT_RAW_PACKED_SHIFT;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_UNORM,
        DXGI_FORMAT_R16G16B16A16_UINT, DXGI_FORMAT_R16G16B16A16_SNORM,
        DXGI_FORMAT_R16G16B16A16_SINT,
    };
    let mut packed_cases = 0;
    for (format, kind, source_format) in [
        (DXGI_FORMAT_R16G16B16A16_FLOAT, 0, DXGI_FORMAT_R32G32B32A32_FLOAT),
        (DXGI_FORMAT_R16G16B16A16_UNORM, 0, DXGI_FORMAT_R32G32B32A32_FLOAT),
        (DXGI_FORMAT_R16G16B16A16_UINT, VIEW_INTEGER, DXGI_FORMAT_R32G32B32A32_UINT),
        (DXGI_FORMAT_R16G16B16A16_SNORM, 0, DXGI_FORMAT_R32G32B32A32_FLOAT),
        (DXGI_FORMAT_R16G16B16A16_SINT, VIEW_INTEGER | VIEW_SIGNED, DXGI_FORMAT_R32G32B32A32_SINT),
    ] {
        let data = [0x3800_3c00, 0x7bff_bc00, 0x8000_0001, 0xffff_7fff];
        let store_data = if kind == 0 {
            [-2.0f32, -0.5, 0.0, 0.5, 1.0, 2.0, 0.125, -1.0].map(f32::to_bits)
        } else if kind & VIEW_SIGNED != 0 {
            [-100000i32, -32768, -1, 0, 1, 32767, 32768, 100000].map(|x| x as u32)
        } else {
            [0, 1, 32768, 65535, 65536, 0x8000_0000, u32::MAX, 0x1234_5678]
        };
        let flags = SLOT_RGB32_RAW | (format.0 as u32) << SLOT_RAW_PACKED_SHIFT
            | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 };
        for element in [0u32, 1, 2, 0x4000_0000, u32::MAX] {
            for writing in [false, true] {
                let shader = if writing { &store_shader } else { &shader };
                let pipeline = if writing { &store_pipeline } else { &pipeline };
                let root = if writing { &store_root } else { &root };
                let mut reference = Vec::new();
                for bias in [0u32, 4, 12] {
                    let native = bias == 0;
                    let prefix = (bias / 4) as usize;
                    let mut source = if !writing && !native { vec![0xA5A5_5A5A; prefix] } else { Vec::new() };
                    if writing { source.extend_from_slice(&store_data); } else { source.extend_from_slice(&data); }
                    if !writing && !native { source.push(0xDEAD_BEEF); }
                    let initial = if writing {
                        vec![0xA5A5_5A5A; if native { 4 } else { prefix + 5 }]
                    } else { vec![0xA5A5_5A5A; 4] };
                    let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
                    metadata[0] = (if writing { 16 } else { 8 }) | kind;
                    metadata[1] = if writing { 8 | kind } else { 1 };
                    metadata[base..base+2].copy_from_slice(&if writing { [0, 32] } else { [if native { 0 } else { flags | bias }, 16] });
                    metadata[base+2..base+4].copy_from_slice(&if writing { [if native { 0 } else { flags | bias }, 16] } else { [0, 16] });
                    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
                    for u in &shader.user_data {
                        constants[u.index as usize] = match (u.root, u.dword) {
                            (RootType::Constants, 0) => SOURCE,
                            (RootType::Constants, 1) => TARGET,
                            (RootType::Constants, 2) => element,
                            (RootType::Constants, _) => 0,
                            other => panic!("unexpected root {other:?}"),
                        };
                    }
                    let mut slots = shader.root_srvs.clone();
                    slots.sort_unstable();
                    let mut roots = vec![(0, Root::Constants(constants))];
                    roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
                        let data = match slot {
                            GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                            SLOT_STRIDES => metadata.clone(),
                            other => panic!("unexpected root SRV {other}"),
                        };
                        (i as u32 + 1, Root::View { srv: true, data })
                    }));
                    let views = [
                        View::Buffer { data: &source, stride: if writing { Stride::Format(source_format, 16) }
                            else if native { Stride::Format(format, 8) } else { Stride::Raw } },
                        if writing && native { View::TypedUav { data: &initial, format, elem_bytes: 8 } }
                        else { View::RawUavData(&initial) },
                    ];
                    let out = host.dispatch(root, pipeline, &Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] })
                        .expect("native packed RGBA16 dispatch");
                    if native {
                        reference = out[0].clone();
                    } else if writing {
                        let mut want = initial.clone();
                        want[prefix..prefix + 4].copy_from_slice(&reference);
                        assert_eq!(out[0], want, "packed store format={format:?} bias={bias} element={element:#x}");
                    } else {
                        if matches!(format.0, 11 | 13) {
                            for (a, b) in out[0].iter().zip(&reference) {
                                assert!((f32::from_bits(*a) - f32::from_bits(*b)).abs() <= 1.2e-7,
                                    "packed normalized load format={format:?} bias={bias} element={element:#x}: {a:#x} != {b:#x}");
                            }
                        } else if format.0 == 10 {
                            for (a, b) in out[0].iter().zip(&reference) {
                                assert!(a == b || f32::from_bits(*a).is_nan() && f32::from_bits(*b).is_nan(),
                                    "packed float load format={format:?} bias={bias} element={element:#x}: {a:#x} != {b:#x}");
                            }
                        } else {
                            assert_eq!(out[0], reference, "packed load format={format:?} bias={bias} element={element:#x}");
                        }
                    }
                    packed_cases += 1;
                }
            }
        }
    }
    println!("PC_PACKED_RGBA16_VIEW PASS: {packed_cases} typed/raw dispatches, all five numeric formats, bounds and preserved padding");

    let mut rgb32_uavs = 0;
    for (format, kind) in [
        (DXGI_FORMAT_R32G32B32_FLOAT, 0),
        (DXGI_FORMAT_R32G32B32_UINT, VIEW_INTEGER),
        (DXGI_FORMAT_R32G32B32_SINT, VIEW_INTEGER | VIEW_SIGNED),
    ] {
        let data = if kind == 0 {
            [0x3f80_0000, 0xc000_0000, 0x4040_0000, 0xbf80_0000, 0x40a0_0000, 0x40c0_0000]
        } else {
            [0xdead_beef, 0x8000_0000, 0x1234_5678, 0xffff_ffff, 1, 2]
        };
        let flags = SLOT_RGB32_RAW | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 };
        for bias in [0u32, 4, 8, 12] {
            for element in [0u32, 1, 2, 0x4000_0000, u32::MAX] {
                let shader = &store_shader;
                let prefix = (bias / 4) as usize;
                let initial = vec![0xA5A5_5A5A; prefix + 7];
                let mut metadata = vec![0u32; base + (null as usize + 1) * 2];
                metadata[0] = 12 | kind;
                metadata[1] = 12 | kind;
                metadata[base..base+2].copy_from_slice(&[0, 24]);
                metadata[base+2..base+4].copy_from_slice(&[flags | bias, 24]);
                let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
                for u in &shader.user_data {
                    constants[u.index as usize] = match (u.root, u.dword) {
                        (RootType::Constants, 0) => SOURCE,
                        (RootType::Constants, 1) => TARGET,
                        (RootType::Constants, 2) => element,
                        (RootType::Constants, _) => 0,
                        other => panic!("unexpected root {other:?}"),
                    };
                }
                let mut slots = shader.root_srvs.clone();
                slots.sort_unstable();
                let mut roots = vec![(0, Root::Constants(constants))];
                roots.extend(slots.into_iter().enumerate().map(|(i, slot)| {
                    let data = match slot {
                        GUEST_VIEW_MAPPING_SLOT => mapping.clone(),
                        SLOT_STRIDES => metadata.clone(),
                        other => panic!("unexpected root SRV {other}"),
                    };
                    (i as u32 + 1, Root::View { srv: true, data })
                }));
                let views = [
                    View::Buffer { data: &data, stride: Stride::Format(format, 12) },
                    View::RawUavData(&initial),
                ];
                let out = host.dispatch(&store_root, &store_pipeline, &Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] })
                    .expect("native RGB32 RAW UAV dispatch");
                let mut want = initial.clone();
                if element < 2 {
                    let n = 3 * element as usize;
                    want[prefix+n..prefix+n+3].copy_from_slice(&data[n..n+3]);
                }
                assert_eq!(out[0], want, "RGB32 store format={format:?} bias={bias} element={element:#x}");
                rgb32_uavs += 1;
            }
        }
    }
    println!("PC_RGB32_RAW_UAV PASS: {rgb32_uavs} three-channel stores, all numeric formats, alignment, overflow and preserved padding");
}
