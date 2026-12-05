//! Legacy console identities. A native PC title has no console model.
//! Selection occurs once, before title binding and execution.

use std::sync::atomic::{AtomicU8, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Legacy CPU-addressable title budget only; not PC VRAM.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

const PC: u8 = 0;
const SERIES_X: u8 = 1;
const SERIES_S: u8 = 2;

static PLATFORM: AtomicU8 = AtomicU8::new(SERIES_X);

const fn encode(console: Option<Console>) -> u8 {
    match console {
        None => PC,
        Some(Console::SeriesX) => SERIES_X,
        Some(Console::SeriesS) => SERIES_S,
    }
}

const fn decode(value: u8) -> Option<Console> {
    match value {
        SERIES_X => Some(Console::SeriesX),
        SERIES_S => Some(Console::SeriesS),
        _ => None,
    }
}

/// None means a native Windows PC, without a fabricated console identity.
pub fn set(console: Option<Console>) {
    PLATFORM.store(encode(console), Ordering::Release);
}

pub fn current() -> Option<Console> {
    decode(PLATFORM.load(Ordering::Acquire))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_pc_has_no_legacy_model() {
        for model in [None, Some(Console::SeriesX), Some(Console::SeriesS)] {
            assert_eq!(decode(encode(model)), model);
        }
        assert_eq!(decode(PC), None);
    }
}
