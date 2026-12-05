//! Opt-in variable staging block sizes. Texture heaps remain fixed at 64 MiB.
use super::*;

const MIB: u64 = 1 << 20;
pub(super) fn adaptive_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_ADAPTIVE_STAGING_BLOCKS").is_some_and(|v| v == "1")
    })
}

/// Smaller initial commitment, with headroom for another comparable request.
/// At most 64 MiB; existing eligible ranges are always searched first.
pub(super) fn growth_size(len: u64, adaptive: bool) -> u64 {
    if !adaptive {
        return BLOCK;
    }
    len.saturating_mul(2)
        .clamp(8 * MIB, BLOCK)
        .next_power_of_two()
}

pub(super) fn growth_fits(capacity: u64, growth: u64, limit: u64) -> bool {
    capacity
        .checked_add(growth)
        .is_some_and(|total| total <= limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn growth_sizes_bound_eligible_requests() {
        for (len, size) in [
            (512, 8 * MIB),
            (4 * MIB, 8 * MIB),
            (5 * MIB, 16 * MIB),
            (9 * MIB, 32 * MIB),
            (17 * MIB, BLOCK),
            (BLOCK / 2, BLOCK),
        ] {
            assert_eq!(growth_size(len, true), size);
            assert_eq!(growth_size(len, false), BLOCK);
            assert!(size >= len);
        }
        assert!(!growth_fits(u64::MAX, 8 * MIB, u64::MAX));
        assert!(growth_fits(8 * MIB, 16 * MIB, 24 * MIB));
        assert!(!growth_fits(8 * MIB, 16 * MIB, 23 * MIB));
    }
    #[test]
    fn mixed_blocks_return_and_trim_exact_bytes() {
        let mut p = Pool::new(8);
        let a = p.add_sized(1, 0, 8 * MIB);
        let b = p.add_sized(2, 0, 32 * MIB);
        let c = p.add(3, 0);
        p.blocks[b].as_mut().unwrap().free.take(512, 512).unwrap();
        p.blocks[c].as_mut().unwrap().free.take(512, 512).unwrap();
        assert_eq!(p.capacity(), 104 * MIB);
        assert_eq!(p.trim_above_capacity(96 * MIB), 8 * MIB);
        assert!(p.blocks[a].is_none());
        assert_eq!(p.trim_above_capacity(0), 0);
        let piece = p.finish_piece(b, 0, 512).unwrap().0;
        p.give_fenced(piece, u64::MAX);
        assert!(!p.reclaim_fenced(u64::MAX - 1));
        assert_eq!(p.trim_above_capacity(0), 0);
        assert!(p.reclaim_fenced(u64::MAX));
        assert_eq!(p.trim_above_capacity(64 * MIB), 32 * MIB);
        assert_eq!(p.capacity(), 64 * MIB);
    }
    #[test]
    #[ignore = "requires native D3D12 upload allocations"]
    fn native_staging_capacity_tradeoff() {
        use std::time::Instant;
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        fn private_bytes() -> u64 {
            let mut c = PROCESS_MEMORY_COUNTERS_EX::default();
            c.cb = std::mem::size_of_val(&c) as u32;
            assert_ne!(
                unsafe {
                    K32GetProcessMemoryInfo(
                        GetCurrentProcess(),
                        (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                        c.cb,
                    )
                },
                0
            );
            c.PrivateUsage as u64
        }
        let host = crate::host::host().expect("native D3D12 device");
        // Warm device and driver allocation path before measuring.
        drop(host.upload_buffer(8 * MIB).unwrap());
        for n in [32usize, 512] {
            for adaptive in [false, true] {
                let mut samples = Vec::new();
                for _ in 0..3 {
                    let before = private_bytes();
                    let mut p = Pool::new(8);
                    let mut creates = 0;
                    let len = 128 * 1024;
                    let size = growth_size(len, adaptive);
                    let mut pieces = Vec::new();
                    let start = Instant::now();
                    for i in 0..n {
                        let (piece, (_, data), _) = p
                            .take_staging_sized(len, 512, i as u64, true, size, || {
                                creates += 1;
                                host.upload_buffer(size)
                            })
                            .unwrap();
                        // SAFETY: this live piece is owned by the test and
                        // never submitted; touch its complete mapped range.
                        unsafe {
                            std::ptr::write_bytes(
                                data.add(piece.start as usize),
                                (i % 251) as u8,
                                len as usize,
                            );
                        }
                        pieces.push((piece, data));
                    }
                    let elapsed = start.elapsed().as_secs_f64() * 1000.;
                    let held = private_bytes();
                    for (i, (piece, data)) in pieces.into_iter().enumerate() {
                        // No GPU use: the mapping is still owned by the pool.
                        unsafe {
                            assert_eq!(*data.add(piece.start as usize), (i % 251) as u8);
                        }
                        p.give_fenced(piece, 0);
                    }
                    let capacity = p.capacity();
                    assert_eq!(capacity, creates * size);
                    let free = capacity - n as u64 * len;
                    assert_eq!(p.trim_empty(n as u64 + 1), capacity);
                    assert_eq!(p.capacity(), 0);
                    samples.push((elapsed, held as i128 - before as i128));
                    println!(
                        "native_blocks adaptive={adaptive} requests={n} creates={creates} capacity_mib={} used_mib={} free_mib={} elapsed_ms={elapsed:.3} private_delta_bytes={}",
                        capacity / MIB,
                        n as u64 * len / MIB,
                        free / MIB,
                        held as i128 - before as i128
                    );
                }
                samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                println!(
                    "native_blocks_median adaptive={adaptive} requests={n} elapsed_ms={:.3}",
                    samples[1].0
                );
            }
        }
        assert!(unsafe { host.device().GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn small_working_set_reserves_less_without_extra_growth() {
        for adaptive in [false, true] {
            let mut p = Pool::new(8);
            let mut creates = 0;
            let mut pieces = Vec::new();
            for i in 0..32 {
                let (piece, _, _) = p
                    .take_staging_sized(
                        128 * 1024,
                        512,
                        i,
                        true,
                        growth_size(128 * 1024, adaptive),
                        || {
                            creates += 1;
                            Some(creates)
                        },
                    )
                    .unwrap();
                pieces.push(piece);
            }
            assert_eq!(creates, 1);
            assert_eq!(p.capacity(), if adaptive { 8 * MIB } else { BLOCK });
            for piece in pieces {
                p.give_fenced(piece, 0);
            }
            assert_eq!(p.trim_empty(100), if adaptive { 8 * MIB } else { BLOCK });
        }
    }
}
