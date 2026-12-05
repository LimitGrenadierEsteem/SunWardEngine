//! Texture layout and transfer regression tests.
use super::*;

fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
    Desc {
        dimension: Dimension::Tex2d,
        width: w,
        height: h,
        depth: 1,
        mips,
        element_bytes: bpe,
        block: 1,
        samples: 1,
        swizzle,
    }
}

#[test]
fn dirty_tiles_match_full_detile() {
    let mut seed = 17u64;
    let mut tested = 0;
    for mode in [
        Swizzle::SW_256B_S,
        Swizzle::SW_256B_D,
        Swizzle::SW_4KB_S,
        Swizzle::SW_4KB_D,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_64KB_S_X,
        Swizzle::SW_64KB_D_X,
    ] {
        for (w, h, bpe, bc) in [
            (257, 129, 4, 1),
            (513, 257, 8, 4),
            (129, 65, 16, 4),
            (197, 71, 1, 1),
        ] {
            let mut d = desc(w, h, 6, bpe, mode);
            d.block = bc;
            d.depth = 2;
            let layout = Layout::new(&d).unwrap();
            if !layout.dirty_tiles_supported() {
                continue;
            }
            let tile = layout.alignment as usize;
            let mut tiled = vec![0x35; layout.size as usize];
            let mut outputs = Vec::new();
            for slice in 0..layout.slices {
                for mip in 0..d.mips {
                    let m = &layout.mips[mip as usize];
                    let pitch = (m.width * bpe).next_multiple_of(256) as usize;
                    let mut out = vec![0x77; pitch * m.height as usize];
                    layout
                        .detile(
                            &tiled,
                            mip,
                            slice,
                            &mut out,
                            pitch,
                            out_len(pitch, m.height),
                        )
                        .unwrap();
                    outputs.push((mip, slice, pitch, out));
                }
            }
            for _ in 0..12 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let lo = seed as usize % tiled.len();
                let hi = (lo + 1 + ((seed >> 32) as usize % (tile * 2))).min(tiled.len());
                tiled[lo..hi].fill((seed >> 24) as u8);
                let (a, b) = layout.dirty_tile_span(lo, hi, tiled.len()).unwrap();
                for (mip, slice, pitch, out) in &mut outputs {
                    layout.detile_dirty_tiles(a,&tiled[a..b],*mip,*slice,out,*pitch).unwrap_or_else(|e| panic!("{e:?} mode {mode:?} mip {mip} slice {slice} span {a}..{b} size {} layout mip {:?}",layout.size,layout.mips[*mip as usize]));
                    let mut reference = vec![0x77; out.len()];
                    layout
                        .detile(&tiled, *mip, *slice, &mut reference, *pitch, out.len())
                        .unwrap();
                    assert_eq!(
                        *out, reference,
                        "mode {:?} mip {} slice {}",
                        mode, mip, slice
                    );
                    tested += 1;
                }
            }
        }
    }
    assert!(tested > 1000);
}

#[test]
#[ignore = "throughput measurement"]
fn dirty_tiles_throughput() {
    use std::time::Instant;
    let layout = Layout::new(&desc(2048, 2048, 1, 4, Swizzle::SW_64KB_S)).unwrap();
    let pitch = 8192usize;
    let mut src = vec![0x37u8; layout.size as usize];
    let mut full = vec![0u8; pitch * 2048];
    let mut partial = full.clone();
    layout.detile(&src, 0, 0, &mut full, pitch, 0).unwrap();
    partial.copy_from_slice(&full);
    let tile = layout.alignment as usize;
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..100usize {
        let lo = ((i * 71) % (src.len() / tile)) * tile;
        let hi = lo + tile;
        src[lo..hi].fill(i as u8);
        for mode in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            if mode == 0 {
                layout
                    .detile(std::hint::black_box(&src), 0, 0, &mut full, pitch, 0)
                    .unwrap();
                std::hint::black_box(&full);
            } else {
                layout
                    .detile_dirty_tiles(
                        lo,
                        std::hint::black_box(&src[lo..hi]),
                        0,
                        0,
                        &mut partial,
                        pitch,
                    )
                    .unwrap();
                std::hint::black_box(&partial);
            }
            times[mode].push(start.elapsed().as_secs_f64() * 1000.0);
        }
        assert_eq!(full, partial);
    }
    for (mode, v) in times.iter_mut().enumerate() {
        v.sort_by(|a, b| a.total_cmp(b));
        println!(
            "mode={mode} median_ms={:.6} p95_ms={:.6}",
            (v[49] + v[50]) / 2.0,
            v[94]
        );
    }
}

fn out_len(pitch: usize, h: u32) -> usize {
    pitch * h as usize
}

#[test]
fn linear_layouts_require_one_sample() {
    let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
    let single = Layout::new(&linear).unwrap();
    assert!(single.addressable());
    assert_eq!(single.size, 256 * 256 * 4);

    for samples in [2, 4, 8] {
        let multisampled = Desc { samples, ..linear };
        assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

        let tiled = Layout::new(&Desc {
            swizzle: Swizzle::SW_64KB_R_X,
            ..multisampled
        })
        .unwrap();
        assert_eq!(tiled.size, single.size * u64::from(samples));
    }
}

/// Sizes past the hardware's 16384 texels per side are refused instead
/// of overflowing the size arithmetic (found by random-input testing).
#[test]
fn extents_past_the_hardware_limit_are_invalid() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
        let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
        assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
        for (w, h) in [
            (MAX_EXTENT + 1, 1),
            (1, MAX_EXTENT + 1),
            (u32::MAX, u32::MAX),
        ] {
            let result = Layout::new(&desc(w, h, 1, 16, swizzle));
            assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
        }
        let mut deep = desc(1, 1, 1, 16, swizzle);
        deep.depth = u32::MAX;
        assert_eq!(Layout::new(&deep), Err(Error::Invalid));
    }
}

#[test]
fn blocks_hold_their_size_in_elements() {
    for log2 in [8u32, 12, 16] {
        let swizzle = match log2 {
            8 => Swizzle::SW_256B_S,
            12 => Swizzle::SW_4KB_S,
            _ => Swizzle::SW_64KB_D,
        };
        for e in 0..5 {
            let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
            let [w, h, d] = l.block;
            assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
            // The pattern covers exactly the block's coordinates.
            assert_eq!(l.pattern[0].len() as u32, w);
            assert_eq!(l.pattern[1].len() as u32, h);
        }
    }
    // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
    let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
    assert_eq!(l.block, [64, 64, 1]);
    assert_eq!((l.size, l.alignment), (65536, 65536));
}

/// Every element of every mip and slice lands on its own address, inside
/// the texture, and tiling then detiling gives the rows back.
#[test]
fn addresses_are_a_bijection_and_copies_round_trip() {
    let cases = [
        desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
        desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
        desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
        desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
        desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
        desc(30, 20, 5, 4, Swizzle::LINEAR),
        desc(83, 31, 6, 1, Swizzle::SW_256B_S),
        Desc {
            block: 4,
            ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
        },
        Desc {
            depth: 3,
            ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
        },
        Desc {
            dimension: Dimension::Tex3d,
            depth: 16,
            ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
        },
    ];
    for d in cases {
        let l = Layout::new(&d).unwrap();
        let mut seen = vec![false; l.size as usize];
        let mut tiled = vec![0u8; l.size as usize];
        let n = d.element_bytes as usize;
        let slices = if d.dimension == Dimension::Tex3d {
            1
        } else {
            d.depth
        };
        for slice in 0..slices {
            for mip in 0..d.mips {
                let m = l.mips[mip as usize];
                let active = m.width as usize * n;
                let row = active + 13;
                let plane = row * m.height as usize + 11;
                let linear: Vec<u8> = (0..plane * m.depth as usize)
                    .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                    .collect();
                l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                let mut back = vec![0xcc; linear.len()];
                l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                for z in 0..m.depth {
                    let base = z as usize * plane;
                    for y in 0..m.height {
                        let start = base + y as usize * row;
                        assert_eq!(back[start..start + active], linear[start..start + active]);
                        assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                        for x in 0..m.width {
                            let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                            let source = start + x as usize * n;
                            assert_eq!(tiled[at..at + n], linear[source..source + n]);
                            assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                            assert!(at.is_multiple_of(n));
                            assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                            seen[at] = true;
                        }
                    }
                    assert!(
                        back[base + plane - 11..base + plane]
                            .iter()
                            .all(|&b| b == 0xcc)
                    );
                }
            }
        }
    }
}

#[test]
fn tiled_chunks_match_element_offsets_with_odd_row_pitches() {
    for swizzle in [
        Swizzle::SW_256B_S,
        Swizzle::SW_256B_D,
        Swizzle::SW_4KB_S,
        Swizzle::SW_4KB_D,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
    ] {
        for n in [1, 2, 4, 8, 16] {
            let l = Layout::new(&Desc {
                depth: 2,
                ..desc(73, 39, 7, n, swizzle)
            })
            .unwrap();
            let n = n as usize;
            let tiled: Vec<_> = (0..l.size)
                .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                .collect();
            let mut retiled = vec![0xbb; tiled.len()];
            let mut expected_tiled = retiled.clone();
            for slice in 0..l.slices {
                for (mip, m) in l.mips.iter().enumerate() {
                    let mip = mip as u32;
                    let bytes = m.width as usize * n;
                    let pitch = bytes + 3;
                    // Keep padding between rows, with exactly the active
                    // bytes in the last row.
                    let len = (m.height as usize - 1) * pitch + bytes;
                    let mut linear = vec![0xcc; len];
                    let mut expected = linear.clone();
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let src = l.offset(mip, x, y, slice).unwrap() as usize;
                            let dst = y as usize * pitch + x as usize * n;
                            expected[dst..][..n].copy_from_slice(&tiled[src..][..n]);
                            expected_tiled[src..][..n].copy_from_slice(&tiled[src..][..n]);
                        }
                    }
                    l.detile(&tiled, mip, slice, &mut linear, pitch, len)
                        .unwrap();
                    assert_eq!(linear, expected, "{swizzle:?} {n} mip {mip} slice {slice}");
                    l.tile(&mut retiled, mip, slice, &expected, pitch, len)
                        .unwrap();
                }
            }
            assert_eq!(retiled, expected_tiled, "{swizzle:?} {n}");
        }
    }
}

/// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
/// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
/// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
#[test]
fn hand_checked_addresses() {
    let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
    assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
    assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
    assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
    assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
    assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
    let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
    assert_eq!(l.block, [16, 16, 1]);
    assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
    assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
    // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
    assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
    assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
}

#[test]
fn layouts_share_identical_swizzle_tables() {
    for (swizzle, kind, dimension, block_log2) in [
        (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
        (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
        (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
        (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
        (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
        (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
        (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
        (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
    ] {
        for element_log2 in 0..5 {
            let d = Desc {
                dimension,
                depth: 8,
                ..desc(128, 96, 7, 1 << element_log2, swizzle)
            };
            let first = Layout::new(&d).unwrap();
            let second = Layout::new(&Desc {
                width: 32,
                height: 24,
                mips: 3,
                depth: 1,
                ..d
            })
            .unwrap();
            let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits));
            assert_eq!(first.pattern, &expected);
            assert!(std::ptr::eq(first.pattern, second.pattern));
            assert!(std::ptr::eq(first.pattern, first.clone().pattern));
        }
    }
}

/// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
/// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
#[test]
fn mip_tail_comes_first() {
    let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
    assert_eq!(l.first_tail_mip, 1);
    assert_eq!(l.size, 2 * 65536);
    assert_eq!(l.mips[0].offset, 65536);
    assert_eq!(
        l.mips[1].tail,
        Some(Tail {
            offset: 32768,
            x: 32,
            y: 0
        })
    );
    assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
    // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
    let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
    assert_eq!(l.first_tail_mip, 3);
    assert_eq!(l.mips[2].offset, 4096);
    assert_eq!(l.mips[1].offset, 8192);
    assert_eq!(l.mips[0].offset, 8192 + 16384);
}

/// A volume deeper than its block keeps its whole chain in the tail when
/// every mip's width and height fit it (addrlib's `mipChainInTail`): each
/// depth slab has its own tail block, holding that slab's slices of
/// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
/// of one block; mip 1's 32 slices span the first two. Addresses from
/// addrlib, as in [`layouts_match_addrlib`].
#[test]
fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
    let l = Layout::new(&Desc {
        dimension: Dimension::Tex3d,
        depth: 64,
        ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
    })
    .unwrap();
    assert_eq!(l.block, [32, 32, 16]);
    assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
    for (mip, x, y, z, address) in [
        (0, 0, 0, 0, 32768),
        (0, 0, 0, 15, 42128),
        (0, 0, 0, 16, 65536 + 32768),
        (0, 15, 15, 63, 3 * 65536 + 49148),
        (1, 0, 0, 0, 16384),
        (1, 0, 0, 16, 65536 + 16384),
        (1, 0, 0, 31, 65536 + 25744),
        (2, 0, 0, 0, 4096),
        (3, 1, 1, 7, 3740),
    ] {
        let at = l.offset(mip, x, y, z);
        assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
    }
}

/// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
/// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
/// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
/// in the tail (`mipChainInTail` is 0; linear has no tail) and an
/// FNV-1a hash of the address of every element (mips in order, then
/// slices, rows and columns; 8 little-endian bytes each). Element sizes
/// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
/// every mode [`Layout::offset`] addresses.
#[test]
fn layouts_match_addrlib() {
    use Dimension::{Tex1d, Tex2d, Tex3d};
    #[rustfmt::skip]
    let cases = [
        // mode, dimension, element bytes, texels per element side,
        // [width, height, depth or array], mips,
        //     (size, first tail mip, hash)
        (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
            (5120, 6, 0x435e_9cad_96ff_dd81)),
        (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
            (13824, 6, 0xbc2b_b84f_c528_7cb3)),
        (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
            (495616, 4, 0x1e87_7240_4dcd_c56e)),
        (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
            (479232, 4, 0xf948_6d1d_511c_d75c)),
        (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
            (8192, 1, 0xaae1_0e3f_15a1_892e)),
        (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
            (65536, 0, 0xf7a3_7fe6_41c2_d565)),
        (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
            (786432, 1, 0xe6b7_50a0_b65e_09a3)),
        (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
            (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
        (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
            (131072, 1, 0xe569_7630_03d8_3e28)),
        (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
            (131072, 1, 0xb1db_1641_adaf_77a6)),
        (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
            (262144, 1, 0xd706_42f5_9a01_5115)),
        (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
            (10240, 5, 0x819a_9c12_81e6_40f2)),
        (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
            (15360, 5, 0xbf1a_74f1_7803_df62)),
        (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
            (9216, 10, 0xd37e_f9ac_a5de_cab4)),
        (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
            (188416, 3, 0xf06b_d42a_7183_90e6)),
        (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
            (8192, 0, 0xbf87_001b_ad72_d375)),
        (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
            (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
        (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
            (262144, 0, 0x5d1a_a7af_c371_e8e5)),
        (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
            (262144, 0, 0x8fec_f010_6542_6225)),
        (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
            (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
        (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
            (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
    ];
    for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
        let [width, height, depth] = extent;
        let d = Desc {
            dimension,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        };
        let l = Layout::new(&d).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (mip, m) in (0..).zip(&l.mips) {
            let slices = if dimension == Tex3d { m.depth } else { depth };
            for z in 0..slices {
                for y in 0..m.height {
                    for x in 0..m.width {
                        for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                        }
                    }
                }
            }
        }
        assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
    }
}

/// The smaller mips lie first: they are read from the memory that holds
/// them alone, as from the whole texture's.
#[test]
fn smaller_mips_need_only_the_start_of_the_texture() {
    for swizzle in [Swizzle::SW_4KB_S, Swizzle(9)] {
        let l = Layout::new(&Desc {
            block: 4,
            ..desc(1024, 1024, 9, 8, swizzle)
        })
        .unwrap();
        assert_eq!(l.bytes_from(0), l.size);
        let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
        assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
        assert!(needs[3] * 4 < l.size, "{needs:?}");
        let tiled: Vec<u8> = (0..l.size).map(|i| (i * 7 >> 3) as u8).collect();
        for mip in 1..9 {
            let m = l.mips[mip as usize];
            let pitch = m.width as usize * 8;
            let read = |tiled: &[u8]| {
                let mut linear = vec![0; pitch * m.height as usize];
                l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize)
                    .map(|()| linear)
            };
            let len = l.bytes_from(mip) as usize;
            assert_eq!(read(&tiled[..len]), read(&tiled));
            assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
        }
    }
    // Slices each hold their chain: the whole texture.
    let l = Layout::new(&Desc {
        depth: 2,
        block: 4,
        ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S)
    })
    .unwrap();
    assert_eq!(l.bytes_from(4), l.size);
}

#[test]
fn depth_stencil_is_two_planes() {
    let t = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: 1920,
        height: 1080,
        depth_or_array: 1,
        mips: 1,
        format: 20,
        samples: 1,
        swizzle: Swizzle::SW_64KB_Z_X,
    })
    .unwrap();
    assert_eq!(t.planes.len(), 2);
    // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
    assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
    assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
    assert_eq!(t.planes[1].layout.size, 2048 * 1280);
    assert!(!t.planes[0].layout.addressable());
}

#[test]
fn texture_copies_reject_overflowing_pitches() {
    let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
    let mut tiled = vec![0; layout.size as usize];
    let mut linear = [0; 32];
    assert_eq!(
        layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
        Err(Error::TooSmall)
    );
    assert_eq!(
        layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
        Err(Error::TooSmall)
    );
}

fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
    Layout::new(&Desc {
        dimension: Dimension::Tex3d,
        depth: 2,
        ..desc(4, 2, 1, 4, swizzle)
    })
    .unwrap()
}

#[test]
fn depth_pitch_rejects_overlapping_detile() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
        let l = volume_pitch_layout(swizzle);
        let tiled = vec![0x42; l.size as usize];
        let mut linear = [0xcc; 72];

        for pitch in [0, 16, 35] {
            assert_eq!(
                l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                Err(Error::TooSmall),
                "{swizzle:?}, pitch {pitch}"
            );

            assert_eq!(linear, [0xcc; 72]);
        }
    }
}

#[test]
fn depth_pitch_rejects_overlapping_tile() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
        let l = volume_pitch_layout(swizzle);
        let mut tiled = vec![0xcc; l.size as usize];
        let linear = [0x42; 72];

        for pitch in [0, 16, 35] {
            assert_eq!(
                l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                Err(Error::TooSmall),
                "{swizzle:?}, pitch {pitch}"
            );

            assert!(tiled.iter().all(|&b| b == 0xcc));
        }
    }
}

#[test]
fn depth_pitch_accepts_exact_and_padded_slices() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
        let l = volume_pitch_layout(swizzle);

        for pitch in [36usize, 40, 64] {
            let len = pitch + 36;
            let mut tiled = vec![0; l.size as usize];

            let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

            let mut back = vec![0xcc; len];

            l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

            l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

            for z in 0..2 {
                for y in 0..2 {
                    let start = z * pitch + y * 20;

                    assert_eq!(back[start..start + 16], linear[start..start + 16]);
                }
            }
        }
    }
}

#[test]
fn volume_copy_rejects_overflowing_depth_pitch() {
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex3d,
        depth: 3,
        ..desc(4, 2, 1, 4, Swizzle::LINEAR)
    })
    .unwrap();
    let tiled = vec![0; layout.size as usize];
    let mut linear = [0; 96];
    assert_eq!(
        layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
        Err(Error::TooSmall)
    );
}

#[test]
fn bad_descriptions_and_buffers_are_refused() {
    assert_eq!(
        Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
        Err(Error::Invalid)
    );
    assert_eq!(
        Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
        Err(Error::Invalid)
    );
    assert_eq!(
        Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
        Err(Error::Invalid)
    );
    let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
    let mut out = vec![0; 64 * 64 * 4];
    assert_eq!(
        l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
        Err(Error::TooSmall)
    );
    assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
}

#[test]
fn linear_fast_path_matches_element_copies_and_preserves_padding() {
    for dimension in [Dimension::Tex2d, Dimension::Tex3d] {
        let mut d = desc(64, 7, 3, 4, Swizzle::LINEAR);
        d.dimension = dimension;
        d.depth = 3;
        let layout = Layout::new(&d).unwrap();
        let slice = if dimension == Dimension::Tex3d { 0 } else { 1 };
        for mip in 0..d.mips {
            let m = &layout.mips[mip as usize];
            let bytes = m.width as usize * 4;
            for pad in [0, 13] {
                let row_pitch = bytes + pad;
                let depth_pitch = row_pitch * m.height as usize + 17;
                let mut linear = vec![0x44; depth_pitch * m.depth as usize];
                let mut expected = vec![0xab; layout.size as usize];
                for z in 0..m.depth {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let at =
                                z as usize * depth_pitch + y as usize * row_pitch + x as usize * 4;
                            let value = x.wrapping_add(y * 127).wrapping_add(z * 4093);
                            linear[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            let to = layout.offset(mip, x, y, slice + z).unwrap() as usize;
                            expected[to..to + 4].copy_from_slice(&linear[at..at + 4]);
                        }
                    }
                }
                let mut tiled = vec![0xab; layout.size as usize];
                layout
                    .tile(&mut tiled, mip, slice, &linear, row_pitch, depth_pitch)
                    .unwrap();
                assert_eq!(tiled, expected, "{dimension:?}, mip={mip}, pad={pad}");
                let mut output = vec![0x44; linear.len()];
                layout
                    .detile(&tiled, mip, slice, &mut output, row_pitch, depth_pitch)
                    .unwrap();
                assert_eq!(output, linear, "{dimension:?}, mip={mip}, pad={pad}");
            }
        }
    }
}
