//! Rate-limited wall and optional thread-CPU profiling. Percentiles use
//! bounded logarithmic histograms; exclusive values exclude instrumented children.
#[cfg(feature = "diagnostics")]
#[path = "profile_watchdog.rs"]
mod watchdog;
#[derive(Clone, Copy, Default)]
pub struct Context {
    #[cfg(feature = "diagnostics")]
    id: u64,
    #[cfg(feature = "diagnostics")]
    name: &'static str,
}
#[cfg(feature = "diagnostics")]
mod imp {
    use super::{Context, watchdog};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;
    use std::{cell::RefCell, marker::PhantomData, rc::Rc};

    const BINS: usize = 32;
    fn bucket(us: u64) -> usize {
        (64 - us.leading_zeros() as usize).min(BINS - 1)
    }
    fn percentile(hist: &[AtomicU64; BINS], pct: u64) -> u64 {
        let counts = hist.each_ref().map(|x| x.load(Relaxed));
        let n: u64 = counts.iter().sum();
        if n == 0 {
            return 0;
        }
        let rank = n.saturating_mul(pct).div_ceil(100);
        let mut sum = 0;
        for (i, c) in counts.into_iter().enumerate() {
            sum += c;
            if sum >= rank {
                return if i == 0 {
                    0
                } else if i == BINS - 1 {
                    u64::MAX
                } else {
                    (1u64 << i) - 1
                };
            }
        }
        0
    }

    pub struct Site {
        count: AtomicU64,
        total_us: AtomicU64,
        max_us: AtomicU64,
        all: AtomicU64,
        wall: AtomicU64,
        exclusive: AtomicU64,
        cpu: AtomicU64,
        exclusive_cpu: AtomicU64,
        cpu_count: AtomicU64,
        hist: [AtomicU64; BINS],
        next_ms: AtomicU64,
    }
    impl Site {
        pub const fn new() -> Self {
            Self {
                count: AtomicU64::new(0),
                total_us: AtomicU64::new(0),
                max_us: AtomicU64::new(0),
                all: AtomicU64::new(0),
                wall: AtomicU64::new(0),
                exclusive: AtomicU64::new(0),
                cpu: AtomicU64::new(0),
                exclusive_cpu: AtomicU64::new(0),
                cpu_count: AtomicU64::new(0),
                hist: [const { AtomicU64::new(0) }; BINS],
                next_ms: AtomicU64::new(0),
            }
        }
        fn record(&self, us: u64, now: u64) -> bool {
            self.count.fetch_add(1, Relaxed);
            self.total_us.fetch_add(us, Relaxed);
            self.max_us.fetch_max(us, Relaxed);
            let next = self.next_ms.load(Relaxed);
            now >= next
                && self
                    .next_ms
                    .compare_exchange(next, now.saturating_add(1000), Relaxed, Relaxed)
                    .is_ok()
        }
        fn observe(&self, wall: u64, exclusive: u64, cpu: Option<u64>, own_cpu: Option<u64>) {
            self.all.fetch_add(1, Relaxed);
            self.wall.fetch_add(wall, Relaxed);
            self.exclusive.fetch_add(exclusive, Relaxed);
            self.hist[bucket(wall)].fetch_add(1, Relaxed);
            if let (Some(cpu), Some(own)) = (cpu, own_cpu) {
                self.cpu_count.fetch_add(1, Relaxed);
                self.cpu.fetch_add(cpu, Relaxed);
                self.exclusive_cpu.fetch_add(own, Relaxed);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Frame {
        id: u64,
        name: &'static str,
        child_wall: u64,
        child_cpu: u64,
        cpu_valid: bool,
    }
    thread_local! {static STACK:RefCell<Vec<Frame>>=const{RefCell::new(Vec::new())};}
    thread_local! {static REMOTE:std::cell::Cell<Context>=const{std::cell::Cell::new(Context{id:0,name:""})};}
    pub fn context() -> Context {
        STACK.with(|s| {
            s.borrow().last().map_or_else(
                || REMOTE.with(|r| r.get()),
                |f| Context {
                    id: f.id,
                    name: f.name,
                },
            )
        })
    }
    pub struct ContextGuard {
        previous: Context,
        _local: PhantomData<Rc<()>>,
    }
    pub fn attach_context(value: Context) -> ContextGuard {
        let previous = REMOTE.with(|r| r.replace(value));
        ContextGuard {
            previous,
            _local: PhantomData,
        }
    }
    impl Drop for ContextGuard {
        fn drop(&mut self) {
            let _ = REMOTE.try_with(|r| r.set(self.previous));
        }
    }
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    fn epoch() -> &'static Instant {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        EPOCH.get_or_init(Instant::now)
    }
    fn threshold_us() -> u64 {
        static THRESHOLD: OnceLock<u64> = OnceLock::new();
        *THRESHOLD.get_or_init(|| crate::logging::slow_profile_threshold_ms().saturating_mul(1000))
    }
    fn cpu_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("SCARLETT_PROFILE_THREAD_CPU").is_some_and(|x| x == "1")
        })
    }
    #[cfg(windows)]
    fn qpc_hz() -> i64 {
        static HZ: OnceLock<i64> = OnceLock::new();
        *HZ.get_or_init(|| {
            if !std::env::var_os("SCARLETT_PROFILE_QPC").is_some_and(|x| x == "1") {
                return 0;
            }
            let mut hz = 0;
            if unsafe {
                windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut hz)
            } == 0
            {
                0
            } else {
                hz.max(0)
            }
        })
    }
    #[cfg(not(windows))]
    fn qpc_hz() -> i64 {
        0
    }
    #[cfg(windows)]
    fn qpc() -> i64 {
        if qpc_hz() == 0 {
            return 0;
        }
        let mut tick = 0;
        if unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut tick) }
            == 0
        {
            0
        } else {
            tick
        }
    }
    #[cfg(not(windows))]
    fn qpc() -> i64 {
        0
    }
    #[cfg(windows)]
    fn thread_cpu() -> Option<u64> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let mut c = FILETIME::default();
        let mut e = FILETIME::default();
        let mut k = FILETIME::default();
        let mut u = FILETIME::default();
        if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } == 0 {
            return None;
        }
        let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64;
        Some(ticks(k).saturating_add(ticks(u)) / 10)
    }
    #[cfg(not(windows))]
    fn thread_cpu() -> Option<u64> {
        None
    }
    fn finish_frame(
        stack: &mut Vec<Frame>,
        id: u64,
        wall: u64,
        cpu: Option<u64>,
    ) -> Option<(u64, Option<u64>)> {
        if stack.last().is_none_or(|f| f.id != id) {
            // A non-LIFO explicit drop invalidates the affected stack.
            stack.clear();
            return None;
        }
        let frame = stack.pop()?;
        let own = cpu
            .filter(|_| frame.cpu_valid)
            .map(|v| v.saturating_sub(frame.child_cpu));
        if let Some(parent) = stack.last_mut() {
            parent.child_wall = parent.child_wall.saturating_add(wall);
            if let Some(c) = cpu {
                parent.child_cpu = parent.child_cpu.saturating_add(c);
            } else {
                parent.cpu_valid = false;
            }
        }
        Some((wall.saturating_sub(frame.child_wall), own))
    }

    pub struct Scope {
        start: Option<Instant>,
        site: &'static Site,
        name: &'static str,
        amount: u64,
        cpu: Option<u64>,
        id: u64,
        parent: u64,
        parent_name: &'static str,
        depth: usize,
        // A scope must finish on the thread that owns its call stack.
        _local: PhantomData<Rc<()>>,
        ticket: Option<watchdog::Ticket>,
        start_qpc: i64,
    }
    impl Scope {
        #[inline]
        pub fn enter(site: &'static Site, name: &'static str, amount: u64) -> Self {
            let enabled = tracing::enabled!(target:"scarlett_core::profile",tracing::Level::DEBUG)
                && threshold_us() != 0;
            let (mut id, mut parent, mut parent_name, mut depth) = (0, 0, "", 0);
            let cpu = if enabled && cpu_enabled() {
                thread_cpu()
            } else {
                None
            };
            let start_qpc = if enabled { qpc() } else { 0 };
            let start = enabled.then(|| {
                let _ = epoch();
                Instant::now()
            });
            if enabled {
                id = NEXT_ID.fetch_add(1, Relaxed);
                STACK.with(|s| {
                    let mut s = s.borrow_mut();
                    depth = s.len();
                    if let Some(f) = s.last() {
                        parent = f.id;
                        parent_name = f.name;
                    } else {
                        let remote = REMOTE.with(|r| r.get());
                        parent = remote.id;
                        parent_name = remote.name;
                    }
                    s.push(Frame {
                        id,
                        name,
                        child_wall: 0,
                        child_cpu: 0,
                        cpu_valid: cpu.is_some(),
                    });
                });
            }
            let ticket = start.and_then(|start| watchdog::Ticket::begin(id, name, start));
            Self {
                start,
                site,
                name,
                amount,
                cpu,
                id,
                parent,
                parent_name,
                depth,
                _local: PhantomData,
                ticket,
                start_qpc,
            }
        }
    }
    impl Drop for Scope {
        fn drop(&mut self) {
            let Some(start) = self.start else {
                return;
            };
            let end = Instant::now();
            let end_qpc = if self.start_qpc > 0 { qpc() } else { 0 };
            drop(self.ticket.take());
            let wall = end
                .duration_since(start)
                .as_micros()
                .min(u128::from(u64::MAX)) as u64;
            let cpu = self
                .cpu
                .and_then(|a| thread_cpu().map(|b| b.saturating_sub(a)));
            let own = STACK
                .try_with(|s| finish_frame(&mut s.borrow_mut(), self.id, wall, cpu))
                .ok()
                .flatten();
            let Some((exclusive, own_cpu)) = own else {
                return;
            };
            self.site.observe(wall, exclusive, cpu, own_cpu);
            if wall < threshold_us() {
                return;
            }
            if self.site.record(wall, epoch().elapsed().as_millis() as u64) {
                tracing::debug!(target:"scarlett_core::profile",
                    method=self.name,elapsed_us=wall,exclusive_us=exclusive,cpu_us=?cpu,exclusive_cpu_us=?own_cpu,
                    amount=self.amount,call_id=self.id,parent_id=self.parent,parent_method=self.parent_name,depth=self.depth,
                    start_us=start.saturating_duration_since(*epoch()).as_micros() as u64,
                    start_qpc=self.start_qpc,end_qpc,qpc_hz=if self.start_qpc>0{qpc_hz()}else{0},
                    slow_count=self.site.count.load(Relaxed),slow_total_us=self.site.total_us.load(Relaxed),slow_max_us=self.site.max_us.load(Relaxed),
                    calls=self.site.all.load(Relaxed),wall_total_us=self.site.wall.load(Relaxed),exclusive_total_us=self.site.exclusive.load(Relaxed),
                    cpu_total_us=self.site.cpu.load(Relaxed),exclusive_cpu_total_us=self.site.exclusive_cpu.load(Relaxed),cpu_samples=self.site.cpu_count.load(Relaxed),
                    p50_us=percentile(&self.site.hist,50),p95_us=percentile(&self.site.hist,95),p99_us=percentile(&self.site.hist,99),
                    thread=?std::thread::current().id(),"slow_method");
            }
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn slow_site_aggregates_without_log_flood() {
            let s = Site::new();
            assert!(s.record(5000, 0));
            assert!(!s.record(7000, 1));
            assert!(s.record(2000, 1000));
            assert_eq!(s.count.load(Relaxed), 3);
            assert_eq!(s.total_us.load(Relaxed), 14000);
            assert_eq!(s.max_us.load(Relaxed), 7000);
        }
        #[test]
        fn histograms_report_bucket_upper_bounds() {
            let s = Site::new();
            for i in 1..=100 {
                s.observe(i, i, None, None);
            }
            assert_eq!(percentile(&s.hist, 50), 63);
            assert_eq!(percentile(&s.hist, 95), 127);
            assert_eq!(percentile(&s.hist, 99), 127);
        }
        #[test]
        fn nested_scope_subtracts_only_direct_children() {
            let f = |id| Frame {
                id,
                name: "test",
                child_wall: 0,
                child_cpu: 0,
                cpu_valid: true,
            };
            let mut s = vec![f(1), f(2), f(3)];
            assert_eq!(finish_frame(&mut s, 3, 20, Some(10)), Some((20, Some(10))));
            assert_eq!(finish_frame(&mut s, 2, 60, Some(30)), Some((40, Some(20))));
            assert_eq!(finish_frame(&mut s, 1, 100, Some(50)), Some((40, Some(20))));
            assert!(s.is_empty());
            let mut s = vec![f(1), f(2)];
            assert_eq!(finish_frame(&mut s, 1, 10, None), None);
            assert!(s.is_empty());
        }
    }
}
#[cfg(feature = "diagnostics")]
pub use imp::{ContextGuard, Scope, Site, attach_context, context};
#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
pub fn context() -> Context {
    Context::default()
}
#[cfg(not(feature = "diagnostics"))]
pub struct ContextGuard;
#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
pub fn attach_context(_: Context) -> ContextGuard {
    ContextGuard
}
#[cfg(not(feature = "diagnostics"))]
pub struct Site;
#[cfg(not(feature = "diagnostics"))]
impl Site {
    pub const fn new() -> Self {
        Self
    }
}
#[cfg(not(feature = "diagnostics"))]
pub struct Scope;
#[cfg(not(feature = "diagnostics"))]
impl Scope {
    #[inline(always)]
    pub fn enter(_: &'static Site, _: &'static str, _: u64) -> Self {
        Self
    }
}
#[macro_export]
macro_rules! profile_scope {
    ($name:literal,$amount:expr) => {
        let _method_profile = {
            static SITE: $crate::profile::Site = $crate::profile::Site::new();
            $crate::profile::Scope::enter(
                &SITE,
                concat!(module_path!(), "::", $name),
                $amount as u64,
            )
        };
    };
}
