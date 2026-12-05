//! Frame bit reader and cached VLC tables.
use super::tables::*;
use std::sync::OnceLock;

// Bitstream reading inside a frame.

pub(super) struct Bits<'a> {
    pub(super) data: &'a [u8],
    pub(super) pos: usize,
    pub(super) end: usize,
}

impl Bits<'_> {
    #[inline]
    fn peek32(&self) -> u32 {
        let shift = self.pos % 8;
        let tail = self.data.get(self.pos / 8..).unwrap_or_default();
        // One word for aligned reads; unaligned reads need one more byte.
        // Preserve zero padding for truncated frames.
        if let [a, b, c, d, rest @ ..] = tail {
            let word = u32::from_be_bytes([*a, *b, *c, *d]);
            if shift == 0 {
                word
            } else {
                (word << shift) | (u32::from(rest.first().copied().unwrap_or(0)) >> (8 - shift))
            }
        } else {
            let mut word = [0; 4];
            word[..tail.len()].copy_from_slice(tail);
            u32::from_be_bytes(word) << shift
        }
    }

    pub(super) fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }

    #[inline]
    pub(super) fn bit(&mut self) -> bool {
        let byte = self.data.get(self.pos / 8).copied().unwrap_or(0);
        let bit = byte & (0x80 >> (self.pos % 8)) != 0;
        self.pos += 1;
        bit
    }

    pub(super) fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    pub(super) fn consumed(&self) -> usize {
        self.pos
    }

    pub(super) fn overread(&self) -> bool {
        self.pos > self.end
    }
}

/// A prefix code built like FFmpeg's `ff_vlc_init_from_lengths`: codes are
/// handed out in table order, each the next free one of its length.
pub(super) struct Vlc {
    /// Left-aligned code, length, symbol; sorted by code.
    codes: Vec<(u32, u8, i32)>,
}

impl Vlc {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Vlc {
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        Vlc { codes }
    }

    pub(super) fn read(&self, bits: &mut Bits) -> i32 {
        let v = bits.peek32();
        let i = self.codes.partition_point(|c| c.0 <= v) - 1;
        let (_, len, symbol) = self.codes[i];
        bits.pos += len as usize;
        symbol
    }
}

pub(super) struct Codes {
    pub(super) scale: Vlc,
    pub(super) scale_rl: Vlc,
    pub(super) coef: [Vlc; 2],
    pub(super) vec4: Vlc,
    pub(super) vec2: Vlc,
    pub(super) vec1: Vlc,
}

pub(super) fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (s as i32, l)),
                ),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(
                VEC4_SYMS
                    .iter()
                    .zip(VEC4_LENS)
                    .map(|(&s, l)| (s as i32 - 1, l)),
            ),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

/// `ff_wma_get_large_val`.
pub(super) fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(data: &[u8], pos: usize) -> u32 {
        let mut word = 0u32;
        for i in 0..32 {
            let at = pos + i;
            let byte = data.get(at / 8).copied().unwrap_or(0);
            word = (word << 1) | u32::from((byte >> (7 - at % 8)) & 1);
        }
        word
    }

    #[test]
    fn word_and_single_bit_reads_match_zero_padded_reference() {
        let data: Vec<u8> = (0..128).map(|i| (i * 73 + 19) as u8).collect();
        for len in 0..=data.len() {
            for pos in 0..=len * 8 + 16 {
                let mut bits = Bits {
                    data: &data[..len],
                    pos,
                    end: len * 8,
                };
                let expected = reference(bits.data, pos);
                assert_eq!(bits.peek32(), expected, "len={len}, bit={pos}");
                assert_eq!(bits.bit(), expected >> 31 != 0);
                assert_eq!(bits.pos, pos + 1);
                for n in [0, 1, 7, 8, 15, 16, 24, 31, 32] {
                    bits.pos = pos;
                    let want = if n == 0 { 0 } else { expected >> (32 - n) };
                    assert_eq!(bits.read(n), want);
                    assert_eq!(bits.pos, pos + n as usize);
                }
            }
        }
    }
}
