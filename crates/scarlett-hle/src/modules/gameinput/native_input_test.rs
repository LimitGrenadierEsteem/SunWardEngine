//! Explicit synthetic input for bounded native-bridge integration tests.
//! This file source never generates OS input or changes foreground windows.
//! Header: NATIVE_POINTER_V1 <ttl_ms:100..2000>
//! Rows: <sequence> <normalized_x> <normalized_y> <buttons:0..7> <wheel_x> <wheel_y>
//! Sequences are strictly increasing integers in1..=2^53. Wheel values are
//! cumulative Win32 units, retained for diagnostics; native wheel routing is
//! still disabled. Start each new session with an all-buttons-up row.

use super::PointerSnapshot;
use std::collections::VecDeque;
use std::io::Read;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

const MAX_BYTES: u64 = 8192;
const MAX_SAMPLES: usize = 64;
const MAX_SEQUENCE: u64 = 1 << 53;
const TEST_WINDOW: usize = usize::MAX - 1;

#[derive(Clone, Copy, Debug)]
struct Sample {
    sequence: u64,
    x: f32,
    y: f32,
    buttons: u32,
    wheel_x: i64,
    wheel_y: i64,
}

struct Batch {
    ttl_ms: u64,
    samples: Vec<Sample>,
}

fn parse(text: &str) -> Option<Batch> {
    if text.len() > MAX_BYTES as usize {
        return None;
    }
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header: Vec<_> = lines.next()?.split_whitespace().collect();
    if header.len() != 2 || header[0] != "NATIVE_POINTER_V1" {
        return None;
    }
    let ttl_ms = header[1].parse::<u64>().ok()?;
    if !(100..=2000).contains(&ttl_ms) {
        return None;
    }
    let mut samples = Vec::new();
    let mut previous = 0;
    for line in lines {
        if samples.len() == MAX_SAMPLES {
            return None;
        }
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 6 {
            return None;
        }
        let sample = Sample {
            sequence: fields[0].parse().ok()?,
            x: fields[1].parse().ok()?,
            y: fields[2].parse().ok()?,
            buttons: fields[3].parse().ok()?,
            wheel_x: fields[4].parse().ok()?,
            wheel_y: fields[5].parse().ok()?,
        };
        if sample.sequence <= previous
            || sample.sequence > MAX_SEQUENCE
            || !sample.x.is_finite()
            || !sample.y.is_finite()
            || !(0.0..1.0).contains(&sample.x)
            || !(0.0..1.0).contains(&sample.y)
            || sample.buttons > 7
            || sample.wheel_x.unsigned_abs() > 1_000_000
            || sample.wheel_y.unsigned_abs() > 1_000_000
        {
            return None;
        }
        previous = sample.sequence;
        samples.push(sample);
    }
    (!samples.is_empty()).then_some(Batch { ttl_ms, samples })
}

#[derive(Default)]
pub(super) struct Feed {
    pub pointer: Option<PointerSnapshot>,
    pub history: Vec<PointerSnapshot>,
}

pub(super) struct TestInput {
    path: PathBuf,
    high_sequence: u64,
    pointer_sequence: u64,
    focus_epoch: u64,
    capture_epoch: u64,
    initialized: bool,
    pending: VecDeque<Sample>,
    history: VecDeque<PointerSnapshot>,
    current: Option<PointerSnapshot>,
    expires: Option<Instant>,
    pub rejected: u64,
}

impl TestInput {
    pub fn new(path: PathBuf) -> Option<Self> {
        if !path.is_absolute() || path.as_os_str().len() > 1024 {
            return None;
        }
        Some(Self {
            path,
            high_sequence: 0,
            pointer_sequence: 0,
            focus_epoch: 0,
            capture_epoch: 0,
            initialized: false,
            pending: VecDeque::new(),
            history: VecDeque::new(),
            current: None,
            expires: None,
            rejected: 0,
        })
    }

    fn clear(&mut self) {
        self.pending.clear();
        self.history.clear();
        self.current = None;
        self.expires = None;
    }

    fn scope(&mut self, focus_epoch: u64, capture_epoch: u64) {
        if self.initialized
            && (self.focus_epoch != focus_epoch || self.capture_epoch != capture_epoch)
        {
            self.clear();
        }
        self.initialized = true;
        self.focus_epoch = focus_epoch;
        self.capture_epoch = capture_epoch;
    }

    fn accept(&mut self, text: &str, age: Duration, now: Instant) {
        let Some(batch) = parse(text) else {
            self.rejected = self.rejected.saturating_add(1);
            self.clear();
            return;
        };
        let newest = batch.samples.last().unwrap().sequence;
        if newest <= self.high_sequence {
            return; // Re-reading or touching a file cannot refresh its lease.
        }
        let previous = self.high_sequence;
        self.high_sequence = newest;
        let remaining = Duration::from_millis(batch.ttl_ms).checked_sub(age);
        let new: Vec<_> = batch
            .samples
            .into_iter()
            .filter(|s| s.sequence > previous)
            .collect();
        if remaining.is_none_or(|v| v.is_zero()) || self.pending.len() + new.len() > MAX_SAMPLES {
            self.rejected = self.rejected.saturating_add(1);
            self.clear();
            return;
        }
        self.pending.extend(new);
        self.expires = now.checked_add(remaining.unwrap());
    }

    pub fn active(&self, focus_epoch: u64, capture_epoch: u64, now: Instant) -> bool {
        self.focus_epoch == focus_epoch
            && self.capture_epoch == capture_epoch
            && self.expires.is_some_and(|deadline| now < deadline)
    }

    fn advance(&mut self, now: Instant) -> Feed {
        if !self.active(self.focus_epoch, self.capture_epoch, now) {
            self.clear();
            return Feed::default();
        }
        if let Some(sample) = self.pending.pop_front() {
            self.pointer_sequence += 1;
            let pointer = PointerSnapshot {
                sequence: self.pointer_sequence,
                epoch: self.focus_epoch,
                window: TEST_WINDOW,
                x: sample.x,
                y: sample.y,
                width: 1,
                height: 1,
                buttons: sample.buttons,
                wheel_x: sample.wheel_x,
                wheel_y: sample.wheel_y,
            };
            self.current = Some(pointer);
            if self.history.len() == 256 {
                self.history.pop_front();
            }
            self.history.push_back(pointer);
        }
        Feed {
            pointer: self.current,
            history: self.history.iter().copied().collect(),
        }
    }

    /// Read-only lease proof for a notification that may wait on a native mutex.
    pub(super) fn activity_deadline(
        &self,
        focus_epoch: u64,
        capture_epoch: u64,
        now: Instant,
    ) -> Option<Instant> {
        if self.active(focus_epoch, capture_epoch, now) {
            self.expires
        } else {
            None
        }
    }

    pub fn poll(&mut self, focus_epoch: u64, capture_epoch: u64, now: Instant) -> Feed {
        self.scope(focus_epoch, capture_epoch);
        let read = (|| {
            let file = std::fs::File::open(&self.path).ok()?;
            let metadata = file.metadata().ok()?;
            if !metadata.is_file() || metadata.len() > MAX_BYTES {
                return None;
            }
            let age = SystemTime::now()
                .duration_since(metadata.modified().ok()?)
                .ok()?;
            let mut bytes = Vec::new();
            file.take(MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
            if bytes.len() > MAX_BYTES as usize {
                return None;
            }
            Some((String::from_utf8(bytes).ok()?, age))
        })();
        if let Some((text, age)) = read {
            self.accept(&text, age, now);
        } else {
            // A removed, malformed, future-dated or oversized source cannot
            // keep a synthetic button held.
            self.clear();
        }
        self.advance(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> TestInput {
        let path = std::env::temp_dir().join("unused-native-pointer-test.txt");
        TestInput::new(path).unwrap()
    }

    #[test]
    fn rejects_unbounded_or_ambiguous_records() {
        for text in [
            "NATIVE_POINTER_V1 2001\n1 .2 .3 0 0 0",
            "NATIVE_POINTER_V1 500\n1 NaN .3 0 0 0",
            "NATIVE_POINTER_V1 500\n1 1 .3 0 0 0",
            "NATIVE_POINTER_V1 500\n1 .2 .3 8 0 0",
            "NATIVE_POINTER_V1 500\n1 .2 .3 0 0 1000001",
            "NATIVE_POINTER_V1 500\n1 .2 .3 0 0 0\n1 .2 .3 1 0 0",
            "NATIVE_POINTER_V1 500\n9007199254740993 .2 .3 0 0 0",
        ] {
            assert!(parse(text).is_none());
        }
    }

    #[test]
    fn ordered_test_samples_are_separate_from_physical_coordinates() {
        let now = Instant::now();
        let mut source = source();
        source.scope(4, 7);
        source.accept(
            "NATIVE_POINTER_V1 1000\n1 .2 .3 0 0 0\n2 .2 .3 1 0 120\n3 .2 .3 0 0 120",
            Duration::ZERO,
            now,
        );
        let a = source.advance(now).pointer.unwrap();
        let b = source.advance(now).pointer.unwrap();
        let c = source.advance(now).pointer.unwrap();
        assert_eq!((a.buttons, b.buttons, c.buttons), (0, 1, 0));
        assert_eq!((a.window, a.width, a.height), (TEST_WINDOW, 1, 1));
        assert_eq!((b.x, b.y, b.wheel_y), (0.2, 0.3, 120));
    }

    #[test]
    fn repeated_content_does_not_renew_expired_test_press() {
        let now = Instant::now();
        let mut source = source();
        source.scope(1, 0);
        let text = "NATIVE_POINTER_V1 100\n1 .2 .3 1 0 0";
        source.accept(text, Duration::ZERO, now);
        assert!(source.advance(now).pointer.is_some());
        source.accept(text, Duration::ZERO, now + Duration::from_millis(200));
        assert!(
            source
                .advance(now + Duration::from_millis(200))
                .pointer
                .is_none()
        );
    }

    #[test]
    fn focus_or_capture_change_drops_queue_without_replaying_file() {
        let now = Instant::now();
        let mut source = source();
        source.scope(1, 0);
        let text = "NATIVE_POINTER_V1 1000\n1 .2 .3 0 0 0\n2 .2 .3 1 0 0";
        source.accept(text, Duration::ZERO, now);
        source.advance(now);
        source.scope(2, 1);
        source.accept(text, Duration::ZERO, now);
        assert!(source.advance(now).pointer.is_none());
    }

    #[test]
    fn old_file_and_invalid_replacement_neutralize_immediately() {
        let now = Instant::now();
        let mut source = source();
        source.scope(1, 0);
        source.accept(
            "NATIVE_POINTER_V1 100\n1 .2 .3 0 0 0",
            Duration::from_secs(1),
            now,
        );
        assert!(source.advance(now).pointer.is_none());
        source.accept("NATIVE_POINTER_V1 1000\n2 .2 .3 1 0 0", Duration::ZERO, now);
        assert!(source.advance(now).pointer.is_some());
        source.accept("bad", Duration::ZERO, now);
        assert!(source.advance(now).pointer.is_none());
    }
}
