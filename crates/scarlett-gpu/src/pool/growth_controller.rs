//! Burst-aware staging growth. Protected by the pool lock.
use super::{BLOCK, block_size};
const MIN: u64 = 8 << 20;
const QUIET_MS: u64 = 500;
const PRESSURE_HOLD_MS: u64 = 1000;
pub(super) struct GrowthController {
    recent_bytes: u64,
    last_growth: Option<u64>,
    pressure_until: u64,
}
impl GrowthController {
    pub(super) const fn new() -> Self {
        Self {
            recent_bytes: 0,
            last_growth: None,
            pressure_until: 0,
        }
    }
    pub(super) fn choose(
        &mut self,
        len: u64,
        now: u64,
        pressure: bool,
        headroom: Option<u64>,
    ) -> u64 {
        if self
            .last_growth
            .is_none_or(|last| now.saturating_sub(last) >= QUIET_MS)
        {
            self.recent_bytes = 0;
        }
        if pressure {
            self.pressure_until = now.saturating_add(PRESSURE_HOLD_MS);
            self.recent_bytes = 0;
        }
        let base = block_size::growth_size(len, true);
        let mut size = if pressure || now < self.pressure_until {
            base
        } else {
            base.max(self.recent_bytes.clamp(MIN, BLOCK).next_power_of_two())
        };
        if let Some(headroom) = headroom {
            while size > base && size > headroom {
                size /= 2;
            }
        }
        size
    }
    pub(super) fn grew(&mut self, now: u64, bytes: u64) {
        if self
            .last_growth
            .is_none_or(|last| now.saturating_sub(last) >= QUIET_MS)
        {
            self.recent_bytes = 0;
        }
        if now >= self.pressure_until {
            self.recent_bytes = self.recent_bytes.saturating_add(bytes).min(BLOCK);
        }
        self.last_growth = Some(now);
    }
}
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_WORKLOAD_STAGING_GROWTH").is_some_and(|v| v == "1")
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn burst_grows_and_quiet_resets() {
        let mut c = GrowthController::new();
        for (i, size) in [MIN, MIN, 2 * MIN, 4 * MIN, BLOCK, BLOCK]
            .into_iter()
            .enumerate()
        {
            let now = i as u64 * 10;
            assert_eq!(c.choose(128 << 10, now, false, None), size);
            c.grew(now, size);
        }
        assert_eq!(c.choose(128 << 10, 550, false, None), MIN);
    }
    #[test]
    fn pressure_is_immediate_and_recovery_has_hysteresis() {
        let mut c = GrowthController::new();
        c.grew(0, BLOCK);
        assert_eq!(c.choose(512, 1, true, None), MIN);
        c.grew(1, MIN);
        assert_eq!(c.choose(512, 999, false, None), MIN);
        c.grew(999, MIN);
        assert_eq!(c.choose(512, 1001, false, None), MIN);
        c.grew(1001, MIN);
        assert_eq!(c.choose(17 << 20, 1002, true, None), BLOCK);
    }
    #[test]
    fn cap_downshifts_but_never_undersizes() {
        let mut c = GrowthController::new();
        c.grew(0, BLOCK);
        assert_eq!(c.choose(512, 1, false, Some(20 << 20)), 16 << 20);
        assert_eq!(c.choose(9 << 20, 2, false, Some(1)), 32 << 20);
    }
    #[test]
    #[ignore = "native upload resource capacity and allocation benchmark"]
    fn native_workload_growth_comparison() {
        use super::super::Pool;
        use std::time::Instant;
        let host = crate::host::host().expect("native D3D12 device");
        drop(host.upload_buffer(MIN).unwrap());
        for n in [32usize, 512] {
            let mut timings = [[0.; 3]; 3];
            for round in 0..3 {
                for j in 0..3 {
                    let mode = (round + j) % 3;
                    let mut pool = Pool::new(8);
                    let mut c = GrowthController::new();
                    let mut creates = 0;
                    let mut pieces = Vec::with_capacity(n);
                    let len = 128 << 10;
                    let start = Instant::now();
                    for i in 0..n {
                        // Model one continuous streaming burst. Virtual timestamps
                        // make policy decisions deterministic across driver timings.
                        let tick = (i / 8) as u64;
                        let size = match mode {
                            0 => BLOCK,
                            1 => block_size::growth_size(len, true),
                            _ => c.choose(len, tick, false, None),
                        };
                        let (piece, (_, data), _) = pool
                            .take_staging_sized(len, 512, tick, true, size, || {
                                creates += 1;
                                if mode == 2 {
                                    c.grew(tick, size);
                                }
                                host.upload_buffer(size)
                            })
                            .unwrap();
                        // SAFETY: exclusively owned mapped range, not submitted.
                        unsafe {
                            std::ptr::write_bytes(
                                data.add(piece.start as usize),
                                (i % 251) as u8,
                                len as usize,
                            );
                        }
                        pieces.push((piece, data));
                    }
                    timings[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                    let cap = pool.capacity();
                    assert_eq!(cap, if n == 32 && mode != 0 { MIN } else { BLOCK });
                    assert_eq!(
                        creates,
                        if n == 32 || mode == 0 {
                            1
                        } else if mode == 1 {
                            8
                        } else {
                            4
                        }
                    );
                    for (i, (p, data)) in pieces.into_iter().enumerate() {
                        unsafe {
                            assert_eq!(*data.add(p.start as usize), (i % 251) as u8);
                        }
                        pool.give_fenced(p, 0);
                    }
                    assert_eq!(pool.trim_empty(n as u64 + 1), cap);
                    println!(
                        "workload_growth requests={n} mode={mode} creates={creates} capacity_mib={} ms={:.3}",
                        cap >> 20,
                        timings[mode][round]
                    );
                }
            }
            for (mode, values) in timings.iter_mut().enumerate() {
                values.sort_by(f64::total_cmp);
                println!(
                    "workload_growth_median requests={n} mode={mode} ms={:.3}",
                    values[1]
                );
            }
        }
        assert!(unsafe { host.device().GetDeviceRemovedReason() }.is_ok());
    }
    #[test]
    fn incremental_capacity_matches_full_scan_through_reuse_and_trim() {
        let mut p = super::super::Pool::new(8);
        let actual = |p: &super::super::Pool<u64>| {
            p.blocks.iter().flatten().map(|b| b.capacity).sum::<u64>()
        };
        for round in 0..128u64 {
            for i in 0..8 {
                p.add_sized(round, 0, MIN << (i % 4));
                assert_eq!(p.capacity(), actual(&p));
            }
            p.trim_above_capacity((round % 5) * MIN);
            assert_eq!(p.capacity(), actual(&p));
            p.trim_spares((round % 3) as usize, true);
            assert_eq!(p.capacity(), actual(&p));
        }
        let before = p.capacity();
        assert_eq!(p.trim_empty(0), before);
        assert_eq!(p.capacity(), 0);
    }
    #[test]
    fn misses_without_growth_do_not_accelerate() {
        let mut c = GrowthController::new();
        for now in 0..100 {
            assert_eq!(c.choose(512, now, false, None), MIN);
        }
    }
}
