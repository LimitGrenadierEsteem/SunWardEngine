//! Weak root-signature interning. The cache never owns a live GPU object.
use super::*;
use crate::pipeline::single_flight::SingleFlight;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, Weak};
use windows::core::Interface;

const CAPACITY: usize = 4096;
type Key = (usize, [u8; 32]);
pub(crate) struct RootRecord {
    pub(crate) signature: ID3D12RootSignature,
    pub(crate) blob: Vec<u8>,
}
type Root = RootRecord;
type Error = windows::core::Error;

struct WeakCache<K: Eq + Hash + Copy, V, E> {
    entries: Mutex<HashMap<K, Weak<V>>>,
    flight: SingleFlight<K, Result<Arc<V>, E>>,
    hits: AtomicU64,
    misses: AtomicU64,
    creates: AtomicU64,
    create_ns: AtomicU64,
    limit: usize,
}

impl<K: Eq + Hash + Copy, V, E: Clone> WeakCache<K, V, E> {
    fn new(limit: usize) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            flight: SingleFlight::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            creates: AtomicU64::new(0),
            create_ns: AtomicU64::new(0),
            limit,
        }
    }

    fn get(&self, key: K) -> Option<Arc<V>> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .and_then(Weak::upgrade)
    }

    fn intern(&self, key: K, create: impl FnOnce() -> Result<V, E>) -> Result<Arc<V>, E> {
        if let Some(value) = self.get(key) {
            self.hits.fetch_add(1, Relaxed);
            return Ok(value);
        }
        let miss = self.misses.fetch_add(1, Relaxed);
        self.flight.run(key, || {
            // A previous flight may have finished between the first lookup
            // and registering this request.
            if let Some(value) = self.get(key) {
                return Ok(value);
            }
            self.creates.fetch_add(1, Relaxed);
            let start = std::time::Instant::now();
            let result = create();
            self.create_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            let value = Arc::new(result?);
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            // Bounded metadata; periodically reclaim dead Weak entries.
            if miss % 128 == 0 {
                entries.retain(|_, v| v.strong_count() != 0);
            }
            if entries.len() < self.limit || entries.contains_key(&key) {
                entries.insert(key, Arc::downgrade(&value));
            }
            Ok(value)
        })
    }

    fn stats(&self) -> [u64; 5] {
        [
            self.hits.load(Relaxed),
            self.misses.load(Relaxed),
            self.creates.load(Relaxed),
            self.flight.stats().1,
            self.create_ns.load(Relaxed),
        ]
    }
}

static ROOTS: OnceLock<WeakCache<Key, Root, Error>> = OnceLock::new();
static SERIALIZATIONS: AtomicU64 = AtomicU64::new(0);
static SERIALIZE_NS: AtomicU64 = AtomicU64::new(0);
static BYPASS_CREATES: AtomicU64 = AtomicU64::new(0);
static BYPASS_NS: AtomicU64 = AtomicU64::new(0);

/// Build only after a miss. Timings include serialization and native creation.
fn build_root(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> Result<Root, Error> {
    let start = std::time::Instant::now();
    let result = {
        let _profile = crate::slow_profile::scope(
            "pipeline_stage",
            "root_serialize",
            params.len() as u64,
            "parameters",
        );
        super::root_factory::serialize_root(params, samplers, compute)
    };
    SERIALIZATIONS.fetch_add(1, Relaxed);
    SERIALIZE_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    let blob = result?;
    // SAFETY: the serialized bytes are owned and remain live for the call.
    let signature = {
        let _profile =
            crate::slow_profile::scope("driver", "CreateRootSignature", blob.len() as u64, "bytes");
        unsafe { device.CreateRootSignature(0, &blob) }?
    };
    Ok(RootRecord { signature, blob })
}

/// The caller must supply active union arms and live table ranges.
pub(super) unsafe fn shared_root(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> Result<Arc<Root>, Error> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let enabled = *ENABLED
        .get_or_init(|| std::env::var_os("SCARLETT_ROOT_SIGNATURE_CACHE").is_none_or(|v| v != "0"));
    if enabled {
        // SAFETY: inherited from caller; no pointer is stored in the key.
        let key = {
            let _profile = crate::slow_profile::scope(
                "pipeline_stage",
                "root_layout_key",
                params.len() as u64,
                "parameters",
            );
            unsafe { super::root_layout::key(params, samplers, compute) }
        };
        if let Some(key) = key {
            return ROOTS
                .get_or_init(|| WeakCache::new(CAPACITY))
                .intern((device.as_raw() as usize, key), || {
                    build_root(device, params, samplers, compute)
                });
        }
    }
    BYPASS_CREATES.fetch_add(1, Relaxed);
    let start = std::time::Instant::now();
    let result = build_root(device, params, samplers, compute).map(Arc::new);
    BYPASS_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    result
}

/// After PSO creation, keep serialized bytes only if another owner or the
/// weak registry can reuse them. The bypass path must not retain a blob per PSO.
pub(super) fn finish_root(mut root: Arc<RootRecord>) -> Arc<RootRecord> {
    if let Some(record) = Arc::get_mut(&mut root) {
        record.blob = Vec::new();
    }
    root
}

pub(crate) fn log_root_cache() {
    static PREVIOUS: Mutex<[u64; 9]> = Mutex::new([0; 9]);
    let [hits, misses, creates, joined, create_ns] = ROOTS.get().map_or([0; 5], WeakCache::stats);
    let next = [
        hits,
        misses,
        creates,
        joined,
        create_ns,
        SERIALIZATIONS.load(Relaxed),
        SERIALIZE_NS.load(Relaxed),
        BYPASS_CREATES.load(Relaxed),
        BYPASS_NS.load(Relaxed),
    ];
    let mut previous = PREVIOUS.lock().unwrap_or_else(|e| e.into_inner());
    if *previous == next {
        return;
    }
    *previous = next;
    drop(previous);
    tracing::info!(
        hits,
        misses,
        creates,
        joined,
        create_ns,
        serializations = next[5],
        serialize_ns = next[6],
        bypass_creates = next[7],
        bypass_ns = next[8],
        "root signature cache totals"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    fn native_device() -> ID3D12Device {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: requests the default native D3D12 adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
        device.unwrap()
    }
    #[test]
    #[ignore = "requires a native D3D12 device with directly indexed heaps"]
    fn native_shared_root_identity_and_lifetime() {
        let device = native_device();
        let a = super::super::root_factory::serialize_root(&[], &[], true).unwrap();
        let b = super::super::root_factory::serialize_root(&[], &[], false).unwrap();
        assert_ne!(a, b);
        // SAFETY: empty parameter lists contain no pointers.
        let x = unsafe { shared_root(&device, &[], &[], true) }.unwrap();
        let y = unsafe { shared_root(&device, &[], &[], true) }.unwrap();
        assert!(Arc::ptr_eq(&x, &y));
        assert_eq!(x.signature.as_raw(), y.signature.as_raw());
        assert_eq!(x.blob, a);
        let z = unsafe { shared_root(&device, &[], &[], false) }.unwrap();
        assert!(!Arc::ptr_eq(&x, &z));
        assert_eq!(z.blob, b);
        let weak = Arc::downgrade(&x);
        drop((x, y));
        assert!(weak.upgrade().is_none());
        let fresh = unsafe { shared_root(&device, &[], &[], true) }.unwrap();
        assert!(!Arc::ptr_eq(&fresh, &z));
    }
    #[test]
    #[ignore = "native D3D12 creation microbenchmark"]
    fn benchmark_native_root_creation() {
        use std::{hint::black_box, time::Instant};
        let device = native_device();
        let params = [D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }];
        const N: usize = 1024;
        let mut samples = [[0.; 9]; 2];
        for round in 0..9 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let cache = WeakCache::<Key, Root, Error>::new(CAPACITY);
                let mut roots = Vec::with_capacity(N);
                let start = Instant::now();
                for _ in 0..N {
                    let params = black_box(&params);
                    let root = if mode == 0 {
                        let (signature, blob) =
                            super::super::root_factory::root_signature(&device, params, &[], true)
                                .unwrap();
                        drop(blob);
                        Arc::new(RootRecord {
                            signature,
                            blob: Vec::new(),
                        })
                    } else {
                        let key =
                            unsafe { super::super::root_layout::key(params, &[], true) }.unwrap();
                        cache
                            .intern((device.as_raw() as usize, key), || {
                                build_root(&device, params, &[], true)
                            })
                            .unwrap()
                    };
                    roots.push(root);
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                if mode == 1 {
                    assert_eq!(cache.stats()[2], 1);
                    assert!(roots.iter().all(|r| Arc::ptr_eq(r, &roots[0])));
                }
                black_box(&roots);
            }
        }
        for r in &mut samples {
            r.sort_by(f64::total_cmp);
        }
        println!(
            "native root requests={N} uncached_ms={:.3} cached_ms={:.3} speedup={:.3}",
            samples[0][4],
            samples[1][4],
            samples[0][4] / samples[1][4]
        );
    }

    /// One fresh process per A/B point. Includes key construction, serialization,
    /// native object creation, weak metadata and final ownership.
    #[test]
    #[ignore = "native D3D12 workload and memory measurements"]
    fn benchmark_root_workload_memory() {
        use std::{hint::black_box, time::Instant};
        use windows::Win32::Graphics::Dxgi::*;
        let device = native_device();
        let adapter: IDXGIAdapter3 = unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid(device.GetAdapterLuid()))
                .unwrap()
        };
        let info = unsafe { adapter.GetDesc1() }.unwrap();
        let adapter_name = String::from_utf16_lossy(&info.Description)
            .trim_end_matches('\0')
            .to_owned();
        let memory = || {
            use windows_sys::Win32::System::ProcessStatus::{
                K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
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
            let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            unsafe {
                adapter
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)
                    .unwrap();
                adapter
                    .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                    .unwrap();
            }
            [
                c.WorkingSetSize as u64,
                c.PrivateUsage as u64,
                local.CurrentUsage,
                shared.CurrentUsage,
            ]
        };
        let params = |reg| {
            [D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: reg,
                        RegisterSpace: 0,
                        Num32BitValues: 8,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            }]
        };
        let n = 4096usize;
        let unique = std::env::var("SUNWARD_ROOT_BENCH_UNIQUE")
            .unwrap_or("1".into())
            .parse::<usize>()
            .unwrap();
        assert!((1..=n).contains(&unique));
        let enabled = std::env::var_os("SCARLETT_ROOT_SIGNATURE_CACHE").is_none_or(|v| v != "0");
        // Warm the device and serializer; the measured layouts are different.
        drop(unsafe { shared_root(&device, &params(8192), &[], true) }.unwrap());
        let before = memory();
        let start = Instant::now();
        let mut roots = Vec::with_capacity(n);
        for i in 0..n {
            roots.push(finish_root(
                unsafe { shared_root(&device, black_box(&params((i % unique) as u32)), &[], true) }
                    .unwrap(),
            ));
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let held = memory();
        let mut identities: Vec<_> = roots.iter().map(|r| Arc::as_ptr(r) as usize).collect();
        identities.sort_unstable();
        identities.dedup();
        assert_eq!(identities.len(), if enabled { unique } else { n });
        println!(
            "root_workload adapter={adapter_name:?} enabled={enabled} requests={n} unique={unique} objects={} ms={elapsed:.3} before={before:?} held={held:?}",
            identities.len()
        );
        drop(roots);
        println!("root_workload released={:?}", memory());
    }

    #[test]
    fn weak_cache_reuses_live_values_and_releases_last_owner() {
        let c = WeakCache::<u32, u32, u32>::new(16);
        let a = c.intern(1, || Ok(7)).unwrap();
        let b = c.intern(1, || panic!("duplicate create")).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        let weak = Arc::downgrade(&a);
        drop((a, b));
        assert!(weak.upgrade().is_none());
        assert_eq!(*c.intern(1, || Ok(8)).unwrap(), 8);
        assert_eq!(c.stats()[2], 2);
    }
    #[test]
    fn weak_cache_is_bounded_and_errors_retry() {
        let c = WeakCache::<u32, u32, u32>::new(2);
        let _a = c.intern(1, || Ok(1)).unwrap();
        let _b = c.intern(2, || Ok(2)).unwrap();
        let _d = c.intern(3, || Ok(3)).unwrap();
        assert!(c.entries.lock().unwrap().len() <= 2);
        assert_eq!(c.intern(4, || Err(9)), Err(9));
        assert_eq!(*c.intern(4, || Ok(4)).unwrap(), 4);
    }
    #[test]
    fn concurrent_root_cache_reuses_one_live_value() {
        let c = WeakCache::<u32, u32, u32>::new(16);
        let start = std::sync::Barrier::new(8);
        let done = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for _ in 0..8 {
                let (c, start, done) = (&c, &start, &done);
                s.spawn(move || {
                    start.wait();
                    let v = c.intern(1, || Ok(42)).unwrap();
                    assert_eq!(*v, 42);
                    done.wait();
                    drop(v);
                });
            }
        });
        assert_eq!(c.stats()[2], 1);
        assert!(c.get(1).is_none());
    }
}
