//! CPU sampling on the monitor worker, never on a render thread.
use std::{collections::VecDeque, ptr::{null, null_mut}, time::{Duration, Instant}};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::System::{Threading::*, SystemInformation::*, Performance::*, Diagnostics::ToolHelp::*};

#[derive(Clone, Default)]
pub(super) struct Reading {
    pub game: Option<f32>,
    pub system: Option<f32>,
    pub physical: Option<u32>,
    pub logical: Option<u32>,
    pub threads: Option<u32>,
    pub game_peak: Option<f32>,
    pub system_peak: Option<f32>,
    pub busiest: Option<(String, f32)>,
    pub per_cpu: Vec<(String, f32)>,
    pub game_history: Vec<f32>,
    pub system_history: Vec<f32>,
}
fn physical() -> Option<u32> {
    let mut bytes = 0u32;
    unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, null_mut(), &mut bytes); }
    if bytes == 0 || bytes > 16*1024*1024 { return None; }
    let mut buf = vec![0usize; (bytes as usize).div_ceil(size_of::<usize>())];
    if unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, buf.as_mut_ptr().cast(), &mut bytes) } == 0 { return None; }
    if bytes as usize > buf.len()*size_of::<usize>() { return None; }
    let data = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), bytes as usize) };
    let mut offset = 0;
    let mut count = 0;
    while offset < data.len() {
        let header = data.get(offset..offset+8)?;
        let kind = i32::from_ne_bytes(header[..4].try_into().ok()?);
        let size = u32::from_ne_bytes(header[4..8].try_into().ok()?) as usize;
        if size < 8 || size > data.len()-offset { return None; }
        if kind == RelationProcessorCore { count += 1; }
        offset += size;
    }
    (count > 0).then_some(count)
}
fn process_ticks() -> Option<u64> {
    let (mut c,mut e,mut k,mut u) = (FILETIME::default(),FILETIME::default(),FILETIME::default(),FILETIME::default());
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c,&mut e,&mut k,&mut u) } == 0 { return None; }
    let ticks = |v: FILETIME| (u64::from(v.dwHighDateTime)<<32)|u64::from(v.dwLowDateTime);
    ticks(k).checked_add(ticks(u))
}
fn game_percent(previous: u64, current: u64, seconds: f64, logical: u32) -> Option<f32> {
    if seconds <= 0. || !seconds.is_finite() || logical == 0 { return None; }
    Some((current.checked_sub(previous)? as f64 / (seconds*10_000_000.0*f64::from(logical))*100.0).clamp(0.,100.) as f32)
}
fn threads() -> Option<u32> {
    unsafe {
        let h = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if h == INVALID_HANDLE_VALUE { return None; }
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
        let mut result = None;
        if Thread32First(h,&mut entry) != 0 {
            let mut count = 0;
            loop {
                if entry.th32OwnerProcessID == std::process::id() { count += 1; }
                entry.dwSize = size_of::<THREADENTRY32>() as u32;
                if Thread32Next(h,&mut entry) == 0 { break; }
            }
            if GetLastError() == ERROR_NO_MORE_FILES { result = Some(count); }
        }
        CloseHandle(h);
        result
    }
}
struct Query { handle: PDH_HQUERY, counter: PDH_HCOUNTER }
impl Drop for Query { fn drop(&mut self) { unsafe { PdhCloseQuery(self.handle); } } }
impl Query {
    fn new() -> Option<Self> {
        let mut q = null_mut();
        if unsafe { PdhOpenQueryW(null(),0,&mut q) } != 0 { return None; }
        let mut result = Self {handle:q,counter:null_mut()};
        let path: Vec<u16> = r"\Processor Information(*)\% Processor Time".encode_utf16().chain([0]).collect();
        if unsafe { PdhAddEnglishCounterW(q,path.as_ptr(),0,&mut result.counter) } != 0 { return None; }
        if unsafe { PdhCollectQueryData(q) } != 0 { return None; }
        Some(result)
    }
    fn sample(&self) -> Option<(Option<f32>,Vec<(String,f32)>)> {
        unsafe {
            if PdhCollectQueryData(self.handle) != 0 { return None; }
            let (mut bytes,mut count) = (0,0);
            if PdhGetFormattedCounterArrayW(self.counter,PDH_FMT_DOUBLE,&mut bytes,&mut count,null_mut()) != PDH_MORE_DATA || bytes == 0 || bytes > 16*1024*1024 { return None; }
            let mut buf = vec![0usize;(bytes as usize).div_ceil(size_of::<usize>())];
            let data = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            if PdhGetFormattedCounterArrayW(self.counter,PDH_FMT_DOUBLE,&mut bytes,&mut count,data) != 0 || count as usize > buf.len()*size_of::<usize>()/size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>() { return None; }
            let mut total = None;
            let mut cpus = Vec::new();
            for item in std::slice::from_raw_parts(data,count as usize) {
                if item.szName.is_null() || item.FmtValue.CStatus > 1 { continue; }
                let v = item.FmtValue.Anonymous.doubleValue;
                if !v.is_finite() { continue; }
                let start = item.szName as usize;
                let base = buf.as_ptr() as usize;
                let end = base+buf.len()*size_of::<usize>();
                if start < base || start >= end || start%2 != 0 { continue; }
                let name = std::slice::from_raw_parts(item.szName,(end-start)/2);
                let Some(len) = name.iter().position(|&x| x==0) else { continue; };
                let name = String::from_utf16_lossy(&name[..len]);
                let value = v.clamp(0.,100.) as f32;
                if name == "_Total" { total = Some(value); }
                else if cpu_id(&name).is_some() { cpus.push((name,value)); }
            }
            cpus.sort_by_key(|(name,_)| cpu_id(name));
            Some((total,cpus))
        }
    }
}
fn cpu_id(s: &str) -> Option<(u32,u32)> {
    let (group,index)=s.split_once(',')?;
    Some((group.parse().ok()?,index.parse().ok()?))
}
type History = VecDeque<(Instant,Option<f32>,Option<f32>)>;
// Exactly 60 half-second slots, oldest first. Gaps remain missing, and
// delayed sampler iterations do not compress the displayed time axis.
fn history_slots(history: &History, now: Instant) -> (Vec<f32>, Vec<f32>) {
    let (mut game, mut system) = (vec![f32::NAN; 60], vec![f32::NAN; 60]);
    for &(t, g, s) in history {
        let age = now.saturating_duration_since(t).as_millis() / 500;
        if age >= 60 { continue; }
        let i = 59 - age as usize;
        game[i] = g.unwrap_or(f32::NAN);
        system[i] = s.unwrap_or(f32::NAN);
    }
    (game, system)
}
fn peaks(history: &History) -> (Option<f32>,Option<f32>) {
    (history.iter().filter_map(|x|x.1).reduce(f32::max),history.iter().filter_map(|x|x.2).reduce(f32::max))
}
pub(super) struct Meter {
    physical: Option<u32>,
    logical: Option<u32>,
    before: Option<u64>,
    last: Instant,
    last_threads: Instant,
    threads: Option<u32>,
    query: Option<Query>,
    history: History,
}
impl Meter {
    pub fn new() -> Self {
        let logical = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
        let now=Instant::now();
        Self { physical:physical(), logical:(logical>0).then_some(logical), before:process_ticks(), last:now, last_threads:now, threads:threads(), query:Query::new(), history:VecDeque::with_capacity(64) }
    }
    pub fn sample(&mut self, now: Instant) -> Reading {
        let current=process_ticks();
        let game=current.zip(self.before).zip(self.logical).and_then(|((a,b),n)|game_percent(b,a,now.duration_since(self.last).as_secs_f64(),n));
        self.before=current;
        self.last=now;
        if now.duration_since(self.last_threads)>=Duration::from_secs(2) {
            self.threads=threads();
            self.last_threads=now;
            if self.query.is_none() { self.query=Query::new(); }
        }
        let sample = self.query.as_ref().and_then(Query::sample);
        if sample.is_none() { self.query = None; }
        let (system,per_cpu)=sample.unwrap_or_default();
        let busiest=per_cpu.iter().max_by(|a,b|a.1.total_cmp(&b.1)).cloned();
        while self.history.front().is_some_and(|x|now.duration_since(x.0)>=Duration::from_secs(30)) { self.history.pop_front(); }
        self.history.push_back((now,game,system));
        let (game_peak,system_peak)=peaks(&self.history);
        let (game_history, system_history) = history_slots(&self.history, now);
        Reading { game,system,physical:self.physical,logical:self.logical,threads:self.threads,game_peak,system_peak,busiest,per_cpu,game_history,system_history }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn normalized_process_time() {
        assert_eq!(game_percent(0,10_000_000,1.,8),Some(12.5));
        assert_eq!(game_percent(0,80_000_000,1.,8),Some(100.));
        assert_eq!(game_percent(10,9,1.,8),None);
        assert_eq!(game_percent(0,1,0.,8),None);
    }
    #[test] fn topology_and_live_sample() {
        let mut m=Meter::new();
        assert!(m.physical.unwrap()>0);
        assert!(m.logical.unwrap()>=m.physical.unwrap());
        assert!(m.threads.unwrap()>0);
        std::thread::sleep(Duration::from_millis(500));
        assert!(m.sample(Instant::now()).game.is_some());
    }
    #[test] fn history_preserves_missing_time_slots() {
        let n=Instant::now();
        let h=VecDeque::from([(n-Duration::from_secs(2),Some(25.),Some(50.)),(n,Some(12.),None)]);
        let (g,s)=history_slots(&h,n);
        assert_eq!(g.len(),60); assert_eq!(g[55],25.); assert_eq!(s[55],50.);
        assert!(g[56].is_nan()); assert_eq!(g[59],12.); assert!(s[59].is_nan());
    }
    #[test] fn peak_ignores_missing() {
        let n=Instant::now();
        assert_eq!(peaks(&VecDeque::from([(n,Some(12.),None),(n,Some(4.),Some(90.))])),(Some(12.),Some(90.)));
        assert_eq!(cpu_id("1,12"),Some((1,12)));
        assert_eq!(cpu_id("1,_Total"),None);
    }
}
