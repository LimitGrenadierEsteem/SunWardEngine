//! Independent, single-flight compilation of the two indirect clamp PSOs.
//! Workers never access guest memory or record command lists.
use super::*;
use std::sync::OnceLock;

static CLAMP: OnceLock<Option<Clamp>> = OnceLock::new();
static BATCH: OnceLock<Option<Clamp>> = OnceLock::new();

fn get(device: &ID3D12Device, batched: bool) -> Option<&'static Clamp> {
    let (cell, source, name) = if batched {
        (&BATCH, batch::SOURCE, "batch")
    } else {
        (&CLAMP, SOURCE, "single")
    };
    cell.get_or_init(|| {
        let start = std::time::Instant::now();
        let result = make_from(device, source);
        tracing::info!(
            kind = name,
            elapsed_us = start.elapsed().as_micros() as u64,
            success = result.is_ok(),
            "indirect clamp PSO compiled"
        );
        match result {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(kind=name,error=%e,"indirect clamp unavailable");
                None
            }
        }
    })
    .as_ref()
}
pub(super) fn clamp() -> Option<&'static Clamp> {
    let _scope = crate::prep_profile::span(PrepScope::IndirectClampAcquire);
    if let Some(c) = CLAMP.get() {
        return c.as_ref();
    }
    get(&host()?.device, false)
}
pub(super) fn batch_clamp() -> Option<&'static Clamp> {
    let _scope = crate::prep_profile::span(PrepScope::IndirectBatchClampAcquire);
    if let Some(c) = BATCH.get() {
        return c.as_ref();
    }
    get(&host()?.device, true)
}
pub(crate) fn prewarm(device: &ID3D12Device) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED
        .get_or_init(|| std::env::var_os("SCARLETT_INDIRECT_PSO_PREWARM").is_some_and(|v| v == "1"))
    {
        return;
    }
    static START: OnceLock<()> = OnceLock::new();
    START.get_or_init(|| {
        for (batched, name) in [(false, "indirect-clamp"), (true, "indirect-batch")] {
            let device = device.clone();
            // The caller can still initialize the same cell if spawning fails.
            if let Err(e) = std::thread::Builder::new()
                .name(name.into())
                .spawn(move || {
                    get(&device, batched);
                })
            {
                tracing::warn!(kind=name,error=%e,"indirect prewarm worker unavailable");
            }
        }
    });
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "native D3D12 PSO compilation and single-flight"]
    fn native_parallel_clamp_cache() {
        let h = host().expect("native D3D12 device");
        std::thread::scope(|s| {
            let workers: Vec<_> = (0..8)
                .map(|i| {
                    s.spawn(move || {
                        let c = get(&h.device, i % 2 == 1).expect("clamp PSO");
                        (i % 2, c as *const Clamp as usize)
                    })
                })
                .collect();
            for w in workers {
                let (kind, ptr) = w.join().unwrap();
                assert_eq!(
                    ptr,
                    get(&h.device, kind == 1).unwrap() as *const Clamp as usize
                );
            }
        });
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }
}
