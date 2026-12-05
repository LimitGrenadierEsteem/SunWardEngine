//! Shared endpoint references, bit interleaving and block writer.
use super::HISTORY;

/// The record's endpoint and index references.
pub(super) fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Two 4-bit symbols, the first on the even bits.
#[inline]
fn interleave(a: u8, b: u8) -> u8 {
    interleave8(a, b) as u8
}

/// Spread a byte's bits into alternating positions in a word.
#[inline]
fn spread8(v: u8) -> u16 {
    let v = u16::from(v);
    let v = (v | (v << 4)) & 0x0f0f;
    let v = (v | (v << 2)) & 0x3333;
    (v | (v << 1)) & 0x5555
}

#[inline]
pub(super) fn interleave8(a: u8, b: u8) -> u16 {
    spread8(a) | (spread8(b) << 1)
}

#[inline]
fn compact4(v: u8) -> u8 {
    let v = v & 0x55;
    let v = (v | (v >> 1)) & 0x33;
    (v | (v >> 2)) & 0x0f
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
pub(super) fn pick<'a, T>(
    i: usize,
    r: usize,
    history: &'a [T],
    dictionary: &'a [T],
    zero: &'a T,
) -> &'a T {
    match r {
        0 => zero,
        r if r <= i => &history[(i - r) % HISTORY],
        r => &dictionary[r - i - 1],
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
pub(super) fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
pub(super) fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(compact4(b)), z(compact4(b >> 1)));
    if odd_first { [odd, even] } else { [even, odd] }
}

/// Index residual plus reference, both left-aligned to 16 bits at their own
/// widths, back to `bits` bits (signed).
pub(super) fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| {
        if b == 0 || b > 16 {
            0
        } else {
            (v as u16) << (16 - b)
        }
    };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
pub(super) struct Bits {
    pub(super) v: u128,
    at: u32,
}

impl Bits {
    pub(super) fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

/// Public BC7 anchor indices: second subset of two; second and third of three.
pub(super) const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaving_matches_bit_by_bit_reference() {
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                let expected = (0..8).fold(0u16, |acc, k| {
                    acc | u16::from(a >> k & 1) << (2 * k) | u16::from(b >> k & 1) << (2 * k + 1)
                });
                assert_eq!(interleave8(a, b), expected);
                assert_eq!(interleave(a, b), expected as u8);
            }
            let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> (2 * k) & 1) << k);
            let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
            let even = z(half(a));
            let odd = z(half(a >> 1));
            assert_eq!(nibbles(a, false), [even, odd]);
            assert_eq!(nibbles(a, true), [odd, even]);
        }
    }
}
