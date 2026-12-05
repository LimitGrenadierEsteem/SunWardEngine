//! Numeric buffer formats and half-precision conversion constants.

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
pub(super) fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
use Numeric::*;
const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
const WIDE: &[Numeric] = &[Uint, Sint, Float];
// Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
// buffer formats have no 5_9_9_9. Channel order from Mesa
// (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
// its 2-bit channel in the lowest bits.
const FAMILIES: [(&[u32], &[Numeric]); 14] = [
    (&[8], NORM),
    (&[16], ALL),
    (&[8, 8], NORM),
    (&[32], WIDE),
    (&[16, 16], ALL),
    (&[11, 11, 10], ALL),     // 10_11_11
    (&[10, 11, 11], ALL),     // 11_11_10
    (&[2, 10, 10, 10], NORM), // 10_10_10_2
    (&[10, 10, 10, 2], NORM), // 2_10_10_10
    (&[8, 8, 8, 8], NORM),
    (&[32, 32], WIDE),
    (&[16, 16, 16, 16], ALL),
    (&[32, 32, 32], WIDE),
    (&[32, 32, 32, 32], WIDE),
];

type Format = (&'static [u32], Numeric);

const fn format_count() -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < FAMILIES.len() {
        count += FAMILIES[i].1.len();
        i += 1;
    }
    count
}

const FORMAT_COUNT: usize = format_count();
const fn format_table() -> [Format; FORMAT_COUNT] {
    let mut table = [(&[] as &[u32], Numeric::Uint); FORMAT_COUNT];
    let (mut family, mut index) = (0, 0);
    while family < FAMILIES.len() {
        let (bits, kinds) = FAMILIES[family];
        let mut kind = 0;
        while kind < kinds.len() {
            table[index] = (bits, kinds[kind]);
            kind += 1;
            index += 1;
        }
        family += 1;
    }
    table
}

/// Direct lookup of a typed-buffer format, with invalid encodings rejected.
pub(super) fn buffer_format(format: u8) -> Option<Format> {
    static FORMATS: [Format; FORMAT_COUNT] = format_table();
    FORMATS.get(usize::from(format.checked_sub(1)?)).copied()
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
pub(super) fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference_format(format: u8) -> Option<Format> {
        let mut n = usize::from(format.checked_sub(1)?);
        for (bits, kinds) in FAMILIES {
            if n < kinds.len() {
                return Some((bits, kinds[n]));
            }
            n -= kinds.len();
        }
        None
    }
    #[test]
    fn all_format_bytes_match_family_scan() {
        for format in 0..=u8::MAX {
            assert_eq!(
                buffer_format(format),
                reference_format(format),
                "format={format}"
            );
        }
    }
}
