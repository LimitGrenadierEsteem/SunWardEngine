//! Lowering: resource_binding.
use super::*;

impl<'a> Lower<'a> {
    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do (channels past the format's read 0, 0, 0, 1).
    // shortcut: the descriptor's channel swizzle is taken as the identity
    // (it is for raw views and the descriptors code builds), elements of 4
    // bytes or more as dword-aligned.
    pub(super) fn format_load(
        &mut self,
        h: V,
        off: V,
        format: u8,
        channels: u32,
    ) -> Result<Vec<V>, Why> {
        let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let total: u32 = bits.iter().sum();
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let load = |l: &mut Self, at: V, n: u32| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, at, u, mask, align],
            );
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, k);
                    l.as_int(x)
                })
                .collect()
        };
        let words = if total < 32 {
            // A byte or half inside the dword that holds it.
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let at = self.s.m.bin(c, Bin::And, off, not3);
            let w = load(self, at, 1)[0];
            let byte = self.s.m.bin(c, Bin::And, off, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            vec![self.s.m.bin(c, Bin::LShr, w, sh)]
        } else {
            load(self, off, total / 32)
        };
        let float = |l: &mut Self, f: V| l.as_int(f);
        let mut out = Vec::new();
        let mut at = 0;
        for &w in bits {
            let word = words[(at / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.s.m.i32(at % 32);
                let t = self.s.m.bin(c, Bin::LShr, word, sh);
                let m = self.s.m.i32((1 << w) - 1);
                self.s.m.bin(c, Bin::And, t, m)
            };
            at += w;
            // Sign-extended from the field's top bit.
            let signed = |l: &mut Self| {
                if w == 32 {
                    return field;
                }
                let k = l.s.m.i32(32 - w);
                let t = l.s.m.bin(c, Bin::Shl, field, k);
                l.s.m.bin(c, Bin::AShr, t, k)
            };
            let f32t = self.s.t.f32;
            // A normalized format's ends are exactly 1.0 and -1.0. The host
            // may divide through a reciprocal and land just below 1.0: RDNA
            // 4 loaded 16_16_UNORM's 65535 as the half 0x3BFF, not 0x3C00.
            let x = match numeric {
                Numeric::Unorm => {
                    let top = (1u64 << w) - 1;
                    let q = if w <= 16 {
                        let q = self.norm_quotient(field, w);
                        self.as_float(q)
                    } else {
                        let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                        let max = self.s.m.f32((top as f32).to_bits());
                        self.s.m.bin(c, Bin::SDiv, f, max)
                    };
                    let (high, one) = (self.s.m.i32(top as u32), self.s.m.f32(1.0f32.to_bits()));
                    let at_top = self.s.m.cmp(c, pred::EQ, field, high);
                    let q = self.s.m.select(c, at_top, one, q);
                    float(self, q)
                }
                Numeric::Snorm => {
                    let s = signed(self);
                    let top = (1u32 << (w - 1)) - 1;
                    let q = if w <= 17 {
                        // The magnitude's quotient, signed (codes at and
                        // below -top are -1.0 below).
                        let (zero, sign) = (self.s.m.i32(0), self.s.m.i32(0x8000_0000));
                        let neg = self.s.m.cmp(c, pred::SLT, s, zero);
                        let minus = self.s.m.bin(c, Bin::Sub, zero, s);
                        let m = self.s.m.select(c, neg, minus, s);
                        let q = self.norm_quotient(m, w - 1);
                        let sign = self.s.m.select(c, neg, sign, zero);
                        let q = self.s.m.bin(c, Bin::Or, q, sign);
                        self.as_float(q)
                    } else {
                        let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                        let max = self.s.m.f32((top as f32).to_bits());
                        self.s.m.bin(c, Bin::SDiv, f, max)
                    };
                    // The lowest value is -1.0 too, as is the one above it.
                    let (high, one) = (self.s.m.i32(top), self.s.m.f32(1.0f32.to_bits()));
                    let at_top = self.s.m.cmp(c, pred::SGE, s, high);
                    let q = self.s.m.select(c, at_top, one, q);
                    let low = self.s.m.i32(top.wrapping_neg());
                    let minus_one = self.s.m.f32((-1.0f32).to_bits());
                    let at_bottom = self.s.m.cmp(c, pred::SLE, s, low);
                    let q = self.s.m.select(c, at_bottom, minus_one, q);
                    float(self, q)
                }
                Numeric::Uscaled => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    float(self, f)
                }
                Numeric::Sscaled => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    float(self, f)
                }
                Numeric::Uint => field,
                Numeric::Sint => signed(self),
                Numeric::Float if w == 32 => field,
                Numeric::Float => {
                    let h = match half_shift(w) {
                        0 => field,
                        k => {
                            let sh = self.s.m.i32(k);
                            self.s.m.bin(c, Bin::Shl, field, sh)
                        }
                    };
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    float(self, f)
                }
            };
            out.push(x);
        }
        let one = match numeric {
            Numeric::Uint | Numeric::Sint => 1,
            _ => 1.0f32.to_bits(),
        };
        for k in out.len() as u32..channels {
            out.push(self.s.m.i32(if k == 3 { one } else { 0 }));
        }
        out.truncate(channels as usize);
        Ok(out)
    }

    /// The bits of the float nearest to `a / d`, `d = 2^w - 1`, for codes
    /// `0 <= a < d` and `w <= 16`: what the console's buffer unit gives for
    /// a normalized code. The host's division is not exact (the RX 6700 XT
    /// returns 8-bit codes one ulp high and some 16-bit codes one ulp low),
    /// and titles truncate `x * d` back to the code (a material index in a
    /// vertex colour's alpha), which a quotient one ulp low turns into the
    /// code below.
    ///
    /// `Q = floor(a * 2^32 / d) = a * K + floor(a * r / d)` with `K =
    /// floor(2^32 / d)` and `r = 2^32 mod d` (no division when `r` is 1:
    /// widths dividing 32). `a / d` is never exact for `0 < a < d` (`d`
    /// odd, `r` coprime to it), so `Q` rounds to 24 bits up exactly when
    /// its highest dropped bit is set, and the result is that integer (at
    /// most 2^24, so its conversion is exact on any host) scaled by a power
    /// of two; `Q` itself when it fits, the quotient's further bits then
    /// lying below half an ulp. That holds for every code of every width but
    /// 11 and 12 (checked for all codes of widths 2 to 16), which take
    /// [`Self::exact_norm`]. The host's conversion of a larger integer is
    /// not relied on: WARP rounds those above 2^31 otherwise.
    pub(super) fn norm_quotient(&mut self, a: V, w: u32) -> V {
        if matches!(w, 11 | 12) {
            return self.exact_norm(a, w);
        }
        let c = self.cur;
        let d = (1u64 << w) - 1;
        let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
        let k = |l: &mut Self, v: u64| l.s.m.i32(v as u32);
        let (one, kv) = (k(self, 1), k(self, kk));
        let mut q = self.s.m.bin(c, Bin::Mul, a, kv);
        if r != 1 {
            let (rv, dv) = (k(self, r), k(self, d));
            let t = self.s.m.bin(c, Bin::Mul, a, rv);
            let more = self.s.m.bin(c, Bin::UDiv, t, dv);
            q = self.s.m.bin(c, Bin::Add, q, more);
        }
        // The bits to drop (1 to 8) from the exponent of `q >> 8`, which
        // converts exactly (fewer than 25 bits); none when `q` fits.
        let k8 = k(self, 8);
        let top = self.s.m.bin(c, Bin::LShr, q, k8);
        let top = self.s.m.cast(c, Cast::UiToFp, top, self.s.t.f32);
        let top = self.as_int(top);
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::LShr, top, k23);
        let bias = k(self, 127 + 15);
        let shift = self.s.m.bin(c, Bin::Sub, e, bias);
        let (zero, b24) = (k(self, 0), k(self, 1 << 24));
        let fits = self.s.m.cmp(c, pred::IULT, q, b24);
        let shift = self.s.m.select(c, fits, zero, shift);
        // Rounded up when the highest dropped bit is set: `a / d` is never
        // exact, so a dropped half is more than half, never a tie.
        let up = self.s.m.bin(c, Bin::Shl, q, one);
        let up = self.s.m.bin(c, Bin::LShr, up, shift);
        let up = self.s.m.bin(c, Bin::And, up, one);
        let m = self.s.m.bin(c, Bin::LShr, q, shift);
        let m = self.s.m.bin(c, Bin::Add, m, up);
        // At most 2^24: exact as a float, and so its scale by 2^(shift - 32).
        let f = self.s.m.cast(c, Cast::UiToFp, m, self.s.t.f32);
        let b95 = k(self, 127 - 32);
        let scale = self.s.m.bin(c, Bin::Add, shift, b95);
        let scale = self.s.m.bin(c, Bin::Shl, scale, k23);
        let scale = self.as_float(scale);
        let f = self.s.m.bin(c, Bin::Mul, f, scale);
        self.as_int(f)
    }

    /// [`Self::norm_quotient`] in integers only, for any width up to 16: `Q`
    /// as there, 8 more bits when that leaves fewer than 25 (codes of wide
    /// formats near 0), then rounded to 24 bits to nearest even with the
    /// remainder as sticky bit, and assembled as float bits.
    pub(super) fn exact_norm(&mut self, a: V, w: u32) -> V {
        let c = self.cur;
        let d = (1u64 << w) - 1;
        let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
        let k = |l: &mut Self, v: u64| l.s.m.i32(v as u32);
        let (one, zero, dv, k8) = (k(self, 1), k(self, 0), k(self, d), k(self, 8));
        let kv = k(self, kk);
        let mut q = self.s.m.bin(c, Bin::Mul, a, kv);
        let mut rem = a;
        if r != 1 {
            let rv = k(self, r);
            let t = self.s.m.bin(c, Bin::Mul, a, rv);
            let more = self.s.m.bin(c, Bin::UDiv, t, dv);
            q = self.s.m.bin(c, Bin::Add, q, more);
            rem = self.s.m.bin(c, Bin::URem, t, dv);
        }
        // The exponent's bias less the 32 (or 40) fraction bits of `q`; the
        // shift below is added.
        let mut bias = k(self, 127 + 23 - 32);
        if kk < 1 << 24 {
            // Fewer than 25 bits for the smallest codes: 8 more.
            let t = self.s.m.bin(c, Bin::Shl, rem, k8);
            let more = self.s.m.bin(c, Bin::UDiv, t, dv);
            let rest = self.s.m.bin(c, Bin::URem, t, dv);
            let wide = self.s.m.bin(c, Bin::Shl, q, k8);
            let wide = self.s.m.bin(c, Bin::Or, wide, more);
            let limit = k(self, 1 << 24);
            let small = self.s.m.cmp(c, pred::IULT, q, limit);
            q = self.s.m.select(c, small, wide, q);
            rem = self.s.m.select(c, small, rest, rem);
            let b40 = k(self, 127 + 23 - 40);
            bias = self.s.m.select(c, small, b40, bias);
        }
        // Bits to drop: the bit length less 24, 1 to 8.
        let mut shift = one;
        for bit in 25..32 {
            let at = k(self, 1 << bit);
            let ge = self.s.m.cmp(c, pred::IUGE, q, at);
            let add = self.s.m.select(c, ge, one, zero);
            shift = self.s.m.bin(c, Bin::Add, shift, add);
        }
        let mant = self.s.m.bin(c, Bin::LShr, q, shift);
        let below = self.s.m.bin(c, Bin::Sub, shift, one);
        let half = self.s.m.bin(c, Bin::LShr, q, below);
        let half = self.s.m.bin(c, Bin::And, half, one);
        let low = self.s.m.bin(c, Bin::Shl, one, below);
        let low = self.s.m.bin(c, Bin::Sub, low, one);
        let low = self.s.m.bin(c, Bin::And, q, low);
        let rest = self.s.m.bin(c, Bin::Or, low, rem);
        let sticky = self.s.m.cmp(c, pred::NE, rest, zero);
        let odd = self.s.m.bin(c, Bin::And, mant, one);
        let tie = self.s.m.select(c, sticky, one, odd);
        let up = self.s.m.bin(c, Bin::And, half, tie);
        let mant = self.s.m.bin(c, Bin::Add, mant, up);
        // Rounding up to 2^24 moves to the next exponent.
        let k24 = k(self, 24);
        let carry = self.s.m.bin(c, Bin::LShr, mant, k24);
        let mant = self.s.m.bin(c, Bin::LShr, mant, carry);
        let e = self.s.m.bin(c, Bin::Add, bias, shift);
        let e = self.s.m.bin(c, Bin::Add, e, carry);
        let k23 = k(self, 23);
        let e = self.s.m.bin(c, Bin::Shl, e, k23);
        let fraction = k(self, 0x7F_FFFF);
        let m = self.s.m.bin(c, Bin::And, mant, fraction);
        let bits = self.s.m.bin(c, Bin::Or, e, m);
        let is_zero = self.s.m.cmp(c, pred::EQ, a, zero);
        self.s.m.select(c, is_zero, zero, bits)
    }

    /// Channels of buffer format `format`, as [`Self::format_load`] gives
    /// them, as d16 data: 16 bits each, two per dword, low half first (an
    /// odd last high half 0). Integer formats keep their low 16 bits; the
    /// others become f16.
    pub(super) fn d16_channels(&mut self, format: u8, channels: Vec<V>) -> Result<Vec<V>, Why> {
        let (_, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let mut halves = Vec::new();
        for x in channels {
            halves.push(if matches!(numeric, Numeric::Uint | Numeric::Sint) {
                let m = self.s.m.i32(0xFFFF);
                self.s.m.bin(c, Bin::And, x, m)
            } else {
                let (f, i32t) = (self.as_float(x), self.s.t.i32);
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            });
        }
        let mut out = Vec::new();
        for pair in halves.chunks(2) {
            out.push(match *pair {
                [lo, hi] => {
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                }
                [lo] => lo,
                _ => unreachable!("chunks of one or two"),
            });
        }
        Ok(out)
    }

    /// The guest's logical offset, without native descriptor padding.
    pub(super) fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// The two words belong to the same retained native root descriptor.
    /// Spilled/CBV accesses keep their existing ABI.
    pub(super) fn root_window(&mut self, param: usize) -> Option<(V, V)> {
        use super::super::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        if rp.root != RootType::Descriptor || crate::spill::is_spilled(self.x.native) {
            return None;
        }
        let biased = self.x.native.used.iter().any(|u| {
            u.root == RootType::Descriptor
                && u.user_data == rp.user_data
                && u.slot == rp.slot
                && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
        });
        if !biased { return None; }
        let root = RootType::Other(USER_VIEW_BIAS);
        Some((self.host_word(root, rp.slot, 0), self.host_word(root, rp.slot, 1)))
    }

    /// Bounds of the original logical byte range, not its padded D3D12
    /// descriptor. Neither component offsets nor alignment bias may wrap
    /// into the prefix. This is emitted before any raw memory operation.
    pub(super) fn checked_view_access(
        &mut self, window: (V, V), base: V, delta: u32, bytes: u32, alignment: u32,
    ) -> (V, V) {
        debug_assert!(bytes > 0 && alignment.is_power_of_two());
        let c = self.cur;
        let (bias, length) = window;
        let delta = self.s.m.i32(delta);
        let last = self.s.m.i32(bytes - 1);
        let logical = self.s.m.bin(c, Bin::Add, base, delta);
        let end = self.s.m.bin(c, Bin::Add, logical, last);
        let physical = self.s.m.bin(c, Bin::Add, logical, bias);
        let physical_end = self.s.m.bin(c, Bin::Add, physical, last);
        let mut valid = self.s.m.cmp(c, pred::IUGE, logical, base);
        for (lhs, rhs, cmp) in [
            (end, logical, pred::IUGE),
            (end, length, pred::IULT),
            (physical, logical, pred::IUGE),
            (physical_end, physical, pred::IUGE),
        ] {
            let yes = self.s.m.cmp(c, cmp, lhs, rhs);
            valid = self.s.m.bin(c, Bin::And, valid, yes);
        }
        let max_bias = self.s.m.i32(15);
        let bias_ok = self.s.m.cmp(c, pred::IULE, bias, max_bias);
        valid = self.s.m.bin(c, Bin::And, valid, bias_ok);
        if alignment > 1 {
            let mask = self.s.m.i32(alignment - 1);
            let low = self.s.m.bin(c, Bin::And, physical, mask);
            let zero = self.s.m.i32(0);
            let aligned = self.s.m.cmp(c, pred::EQ, low, zero);
            valid = self.s.m.bin(c, Bin::And, valid, aligned);
        }
        (physical, valid)
    }

    /// Load one logical scalar. Out-of-range loads do not execute a
    /// physical read, even for direct root descriptors without hardware
    /// bounds. Sub-dword loads touch the second dword only if needed.
    pub(super) fn bounded_view_load(
        &mut self, h: V, window: (V, V), base: V, delta: u32, bytes: u32, signed: bool,
    ) -> V {
        let (physical, valid) = self.checked_view_access(
            window, base, delta, bytes, if bytes == 4 { 4 } else { 1 },
        );
        let at = self.begin_guarded(Some(valid));
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let value = if bytes == 4 {
            self.raw_dwords(h, physical, 1)[0]
        } else {
            debug_assert!(matches!(bytes, 1 | 2));
            let three = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, physical, three);
            let aligned = self.s.m.bin(c, Bin::Sub, physical, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, three);
            let low = self.raw_dwords(h, aligned, 1)[0];
            let mut value = self.s.m.bin(c, Bin::LShr, low, shift);
            if bytes == 2 {
                let straddles = self.s.m.cmp(c, pred::EQ, within, three);
                let next = self.begin_guarded(Some(straddles));
                let c = self.cur;
                let four = self.s.m.i32(4);
                let second = self.s.m.bin(c, Bin::Add, aligned, four);
                let high = self.raw_dwords(h, second, 1)[0];
                let eight = self.s.m.i32(8);
                let high = self.s.m.bin(c, Bin::Shl, high, eight);
                let high = self.end_guarded(next, &[(high, zero)])[0];
                value = self.s.m.bin(self.cur, Bin::Or, value, high);
            }
            let left = self.s.m.i32(32 - 8 * bytes);
            let value = self.s.m.bin(self.cur, Bin::Shl, value, left);
            self.s.m.bin(self.cur, if signed { Bin::AShr } else { Bin::LShr }, value, left)
        };
        self.end_guarded(at, &[(value, zero)])[0]
    }

    /// Formatted loads still decode the original format. Validate the
    /// entire logical element before the existing conversion reads it.
    pub(super) fn bounded_format_load(
        &mut self, h: V, window: (V, V), off: V, format: u8, channels: u32,
    ) -> Result<Vec<V>, Why> {
        let (bits, _) = buffer_format(format).ok_or("a buffer format")?;
        let bytes = bits.iter().sum::<u32>().div_ceil(8);
        let alignment = bytes.min(4).next_power_of_two();
        let (physical, valid) = self.checked_view_access(window, off, 0, bytes, alignment);
        let at = self.begin_guarded(Some(valid));
        let words = self.format_load(h, physical, format, channels)?;
        let zero = self.s.m.i32(0);
        let words: Vec<_> = words.into_iter().map(|w| (w, zero)).collect();
        Ok(self.end_guarded(at, &words))
    }

    /// Resolve metadata and resource handles through the same physical
    /// descriptor index. Choices made per lane and at control-flow joins
    /// must select the corresponding stride *and* logical extent.
    fn native_metadata_slot(&mut self, src: &Source, allow_table: bool) -> Result<Option<(V, u8)>, Why> {
        use super::super::shader::{native_view_extents, view_heap_limit, SLOT_STRIDES, SLOT_TABLE_STRIDES};
        if !native_view_extents() { return Ok(None); }
        let mut direct = false;
        let mut table = false;
        for leaf in src.leaves() {
            let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = leaf else {
                return Ok(None);
            };
            match self.scalar.get(load).and_then(|a| self.x.native.layout.get(a.param)).map(|p| p.root) {
                Some(RootType::ResourceHeap) => direct = true,
                Some(RootType::Table) => table = true,
                _ => return Ok(None),
            }
        }
        if direct && table && !allow_table { return Err("mixed direct heap and table scalar descriptors"); }
        if !direct && (!table || !allow_table) { return Ok(None); }
        let slot = match src {
            Source::Phi { block, args } => self.descriptor_phi(*block, args, false, 8)?,
            _ => self.lane_heap_index(src, false)?,
        };
        let c = self.cur;
        let last = self.s.m.i32(view_heap_limit());
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        Ok(Some((slot, if direct { SLOT_STRIDES } else { SLOT_TABLE_STRIDES })))
    }

    /// Fetch the immutable extent word and logical length from the same
    /// physical descriptor as the handle, including lane-wise choices.
    pub(super) fn slot_extent_words(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        use super::super::shader::{SLOT_EXTENT_BASE, SLOT_EXTENT_BYTES};
        let Some((slot, srv)) = self.native_metadata_slot(src, true)? else { return Ok(None); };
        let c = self.cur;
        let stride = self.s.m.i32(SLOT_EXTENT_BYTES);
        let base = self.s.m.i32(SLOT_EXTENT_BASE);
        let at = self.s.m.bin(c, Bin::Mul, slot, stride);
        let at = self.s.m.bin(c, Bin::Add, at, base);
        let h = self.s.root_srv_handle(srv);
        let words = self.raw_dwords(h, at, 2);
        Ok(Some((words[0], words[1])))
    }

    /// The flags are never part of a physical byte coordinate. All other
    /// unexpected high bits remain invalid under checked_view_access.
    pub(super) fn slot_window(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some((word, length)) = self.slot_extent_words(src)? else { return Ok(None); };
        let mask = self.s.m.i32(!super::super::shader::SLOT_RGB32_FLAGS);
        let bias = self.s.m.bin(self.cur, Bin::And, word, mask);
        Ok(Some((bias, length)))
    }

    /// A typed read may select an ordinary typed view or an alignment-
    /// independent RAW representation of a 2/3/4-component dword vector.
    /// Each branch uses a correctly annotated physical descriptor.
    pub(super) fn native_typed_load(
        &mut self, site: Site, src: &Source, index: V, count: u32, u: u32,
    ) -> Result<Option<Vec<V>>, Why> {
        use super::super::shader::{SLOT_RGB32_RAW, SLOT_RGB32_INTEGER, SLOT_RGB32_FLAGS};
        let Some((word, length)) = self.slot_extent_words(src)? else { return Ok(None); };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let raw_flag = self.s.m.i32(SLOT_RGB32_RAW);
        let int_flag = self.s.m.i32(SLOT_RGB32_INTEGER);
        let raw = self.s.m.bin(c, Bin::And, word, raw_flag);
        let not_raw = self.s.m.cmp(c, pred::EQ, raw, zero);
        let raw = self.s.m.cmp(c, pred::NE, raw, zero);
        let integer = self.s.m.bin(c, Bin::And, word, int_flag);
        let integer = self.s.m.cmp(c, pred::NE, integer, zero);
        let mask = self.s.m.i32(!SLOT_RGB32_FLAGS);
        let bias = self.s.m.bin(c, Bin::And, word, mask);
        let stride = self.native_slot_stride(src)?.ok_or("native typed vector stride")?;
        let packed = self.raw_packed_format(word);
        let full_width = self.s.m.cmp(self.cur, pred::EQ, packed, zero);
        let raw_branch = self.begin_guarded(Some(raw));
        let logical = self.checked_view_index(index, stride, zero);
        let h = self.handle(site, src, false, (11 | u, 0))?;
        let mut words = vec![zero; count as usize];
        for channels in [2u32, 3, 4] {
            let bytes = self.s.m.i32(channels * 4);
            let is_width = self.s.m.cmp(self.cur, pred::EQ, stride, bytes);
            let is_width = self.s.m.bin(self.cur, Bin::And, full_width, is_width);
            let width_branch = self.begin_guarded(Some(is_width));
            let (physical, valid) = self.checked_view_access((bias, length), logical, 0, channels * 4, 4);
            let read = self.begin_guarded(Some(valid));
            let fetched = self.raw_dwords(h, physical, count.min(channels));
            let pairs: Vec<_> = fetched.into_iter().map(|w| (w, zero)).collect();
            let mut fetched = self.end_guarded(read, &pairs);
            // Missing channels have native typed defaults (zero and alpha
            // one), including out-of-range RGB/RG element reads.
            while fetched.len() < count as usize {
                let value = if fetched.len() == 3 {
                    let one = self.s.m.i32(1);
                    let float_one = self.s.m.i32(1.0f32.to_bits());
                    self.s.m.select(self.cur, integer, one, float_one)
                } else { zero };
                fetched.push(value);
            }
            let pairs: Vec<_> = fetched.into_iter().zip(words).collect();
            words = self.end_guarded(width_branch, &pairs);
        }
        // The packed RGBA16 path reuses the already validated numerical
        // decoder. The descriptor's stride remains eight physical bytes.
        for (dxgi, gfx10) in [(10, 71), (11, 65), (12, 69), (13, 66), (14, 70)] {
            let code = self.s.m.i32(dxgi);
            let tagged = self.s.m.cmp(self.cur, pred::EQ, packed, code);
            let eight = self.s.m.i32(8);
            let width = self.s.m.cmp(self.cur, pred::EQ, stride, eight);
            let tagged = self.s.m.bin(self.cur, Bin::And, tagged, width);
            let branch = self.begin_guarded(Some(tagged));
            let (physical, valid) = self.checked_view_access((bias, length), logical, 0, 8, 4);
            let read = self.begin_guarded(Some(valid));
            let mut fetched = self.format_load(h, physical, gfx10, count)?;
            fetched.truncate(count as usize);
            let pairs: Vec<_> = fetched.into_iter().map(|w| (w, zero)).collect();
            let fetched = self.end_guarded(read, &pairs);
            let pairs: Vec<_> = fetched.into_iter().zip(words).collect();
            words = self.end_guarded(branch, &pairs);
        }
        let pairs: Vec<_> = words.into_iter().map(|w| (w, zero)).collect();
        let raw_words = self.end_guarded(raw_branch, &pairs);
        let typed_branch = self.begin_guarded(Some(not_raw));
        let h = self.handle(site, src, false, (10 | u, 0x409))?;
        if u & 0x1000 != 0 { self.s.flags |= super::super::shader::flags::TYPED_UAV_LOADS; }
        let iu = self.s.m.undef(self.s.t.i32);
        let r = self.s.op(self.cur, "bufferLoad.f32", Attr::ReadOnly,
            self.s.t.res_ret, 68, &[h, index, iu]);
        let typed_words: Vec<_> = (0..count).map(|k| {
            let f = self.s.m.extract(self.cur, r, k);
            self.as_int(f)
        }).collect();
        let pairs: Vec<_> = typed_words.into_iter().zip(raw_words).collect();
        Ok(Some(self.end_guarded(typed_branch, &pairs)))
    }

    fn raw_packed_format(&mut self, word: V) -> V {
        use super::super::shader::{SLOT_RAW_PACKED_MASK, SLOT_RAW_PACKED_SHIFT};
        let mask = self.s.m.i32(SLOT_RAW_PACKED_MASK);
        let shift = self.s.m.i32(SLOT_RAW_PACKED_SHIFT);
        let tag = self.s.m.bin(self.cur, Bin::And, word, mask);
        self.s.m.bin(self.cur, Bin::LShr, tag, shift)
    }

    /// Convert one typed store channel to the exact 16-bit format, before
    /// packing two channels into one dword. The logical view owns all eight
    /// bytes, so no read-modify-write of an adjacent resource is needed.
    fn packed16_store_channel(&mut self, value: V, format: u32) -> V {
        let c = self.cur;
        let mask = self.s.m.i32(0xffff);
        let bits = match format {
            10 => {
                let f = self.as_float(value);
                self.s.op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f])
            }
            12 => {
                let max = self.s.m.i32(65535);
                let fits = self.s.m.cmp(c, pred::IULE, value, max);
                self.s.m.select(c, fits, value, max)
            }
            14 => {
                let min = self.s.m.i32((-32768i32) as u32);
                let max = self.s.m.i32(32767);
                let low = self.s.m.cmp(c, pred::SLT, value, min);
                let value = self.s.m.select(c, low, min, value);
                let high = self.s.m.cmp(c, pred::SGT, value, max);
                self.s.m.select(c, high, max, value)
            }
            11 | 13 => {
                let f = self.as_float(value);
                let low = self.s.m.f32(if format == 11 { 0.0f32 } else { -1.0f32 }.to_bits());
                let high = self.s.m.f32(1.0f32.to_bits());
                let f = self.binary(35, f, low);
                let f = self.binary(36, f, high);
                let scale = self.s.m.f32(if format == 11 { 65535.0f32 } else { 32767.0f32 }.to_bits());
                let f = self.s.m.bin(c, Bin::Mul, f, scale);
                // The native typed conversion on the tested discrete GPU
                // rounds to nearest, with exact halfway values toward zero.
                let rounded = self.unary(26, f);
                let truncated = self.unary(29, f);
                let fraction = self.s.m.bin(c, Bin::Sub, f, truncated);
                let magnitude = self.unary(6, fraction);
                let half = self.s.m.f32(0.5f32.to_bits());
                let tie = self.s.m.cmp(c, pred::OEQ, magnitude, half);
                let f = self.s.m.select(c, tie, truncated, rounded);
                self.s.m.cast(c, if format == 11 { Cast::FpToUi } else { Cast::FpToSi }, f, self.s.t.i32)
            }
            _ => unreachable!("packed RGBA16 format"),
        };
        self.s.m.bin(c, Bin::And, bits, mask)
    }

    /// Store the exact vector channels on the retained UAV owner. No
    /// padding writes, no wrapped index, no typed annotation of RAW slots.
    pub(super) fn native_typed_store(
        &mut self, site: Site, src: &Source, index: V, vals: &[V], guard: Option<V>, u: u32,
    ) -> Result<bool, Why> {
        use super::super::shader::{SLOT_RGB32_RAW, SLOT_RGB32_FLAGS};
        let Some((word, length)) = self.slot_extent_words(src)? else { return Ok(false); };
        let stride = self.native_slot_stride(src)?.ok_or("native typed vector stride")?;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let flag = self.s.m.i32(SLOT_RGB32_RAW);
        let tagged = self.s.m.bin(c, Bin::And, word, flag);
        let raw = self.s.m.cmp(c, pred::NE, tagged, zero);
        let typed = self.s.m.cmp(c, pred::EQ, tagged, zero);
        let mask = self.s.m.i32(!SLOT_RGB32_FLAGS);
        let bias = self.s.m.bin(c, Bin::And, word, mask);
        let packed = self.raw_packed_format(word);
        let full_width = self.s.m.cmp(self.cur, pred::EQ, packed, zero);
        let guarded = self.begin_guarded(guard);
        let branch = self.begin_guarded(Some(raw));
        let logical = self.checked_view_index(index, stride, zero);
        let h = self.handle(site, src, false, (11 | u, 0))?;
        let iu = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        let void = self.s.t.void;
        for channels in [2u32, 3, 4] {
            let bytes = self.s.m.i32(channels * 4);
            let width = self.s.m.cmp(self.cur, pred::EQ, stride, bytes);
            let width = self.s.m.bin(self.cur, Bin::And, full_width, width);
            let (physical, valid) = self.checked_view_access((bias, length), logical, 0, channels * 4, 4);
            let valid = self.s.m.bin(self.cur, Bin::And, width, valid);
            let write = self.begin_guarded(Some(valid));
            let mut args = vec![h, physical, iu];
            args.extend(vals.iter().take(channels as usize).copied());
            args.resize(7, iu);
            args.push(self.s.m.i8((1u8 << channels) - 1));
            args.push(align);
            self.s.op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
            self.end_guarded(write, &[]);
        }
        for format in 10..=14 {
            let code = self.s.m.i32(format);
            let tagged = self.s.m.cmp(self.cur, pred::EQ, packed, code);
            let eight = self.s.m.i32(8);
            let width = self.s.m.cmp(self.cur, pred::EQ, stride, eight);
            let tagged = self.s.m.bin(self.cur, Bin::And, tagged, width);
            let (physical, valid) = self.checked_view_access((bias, length), logical, 0, 8, 4);
            let valid = self.s.m.bin(self.cur, Bin::And, tagged, valid);
            let write = self.begin_guarded(Some(valid));
            let mut words = Vec::new();
            for pair in vals.chunks_exact(2) {
                let lo = self.packed16_store_channel(pair[0], format);
                let hi = self.packed16_store_channel(pair[1], format);
                let shift = self.s.m.i32(16);
                let hi = self.s.m.bin(self.cur, Bin::Shl, hi, shift);
                words.push(self.s.m.bin(self.cur, Bin::Or, lo, hi));
            }
            let mask = self.s.m.i8(3);
            self.s.op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140,
                &[h, physical, iu, words[0], words[1], iu, iu, mask, align]);
            self.end_guarded(write, &[]);
        }
        self.end_guarded(branch, &[]);
        let branch = self.begin_guarded(Some(typed));
        let h = self.handle(site, src, false, (10 | u, 0x409))?;
        let mut args = vec![h, index, iu];
        args.extend(vals.iter().map(|&v| self.as_float(v)));
        args.push(self.s.m.i8(15));
        self.s.op(self.cur, "bufferStore.f32", Attr::NoUnwind, void, 69, &args);
        self.end_guarded(branch, &[]);
        self.end_guarded(guarded, &[]);
        Ok(true)
    }

    /// Original structure stride, independent of the RAW representation.
    pub(super) fn native_slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Some((slot, srv)) = self.native_metadata_slot(src, true)? else { return Ok(None); };
        let c = self.cur;
        let two = self.s.m.i32(2);
        let at = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(srv);
        let word = self.raw_dwords(h, at, 1)[0];
        let mask = self.s.m.i32(super::super::shader::VIEW_STRIDE_BITS);
        let stride = self.s.m.bin(c, Bin::And, word, mask);
        let cbv = self.s.m.i32(super::super::shader::SLOT_CONSTANTS);
        let zero = self.s.m.i32(0);
        let marked = self.s.m.cmp(c, pred::EQ, stride, cbv);
        Ok(Some(self.s.m.select(c, marked, zero, stride)))
    }

    /// Saturate overflowing unsigned byte-coordinate arithmetic to an
    /// invalid logical address. u32::MAX can never be inside a u32 extent.
    pub(super) fn checked_view_add(&mut self, lhs: V, rhs: V) -> V {
        let c = self.cur;
        let sum = self.s.m.bin(c, Bin::Add, lhs, rhs);
        let valid = self.s.m.cmp(c, pred::IUGE, sum, lhs);
        let invalid = self.s.m.i32(u32::MAX);
        self.s.m.select(c, valid, sum, invalid)
    }

    pub(super) fn checked_view_index(&mut self, element: V, stride: V, off: V) -> V {
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let invalid = self.s.m.i32(u32::MAX);
        let nonzero = self.s.m.cmp(c, pred::NE, stride, zero);
        let divisor = self.s.m.select(c, nonzero, stride, one);
        let max_element = self.s.m.bin(c, Bin::UDiv, invalid, divisor);
        let fits = self.s.m.cmp(c, pred::IULE, element, max_element);
        let valid = self.s.m.bin(c, Bin::And, nonzero, fits);
        let bytes = self.s.m.bin(c, Bin::Mul, element, stride);
        let bytes = self.s.m.select(c, valid, bytes, invalid);
        self.checked_view_add(bytes, off)
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    pub(super) fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// A handle for the descriptor `src` read at `site`.
    pub(super) fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        if !sampler
            && super::super::guest_view_mapping()
            && super::super::guest_view_null_offset(props).is_none()
        {
            return Err("a view type without a compatible null descriptor");
        }
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                let (index, bounded) = self.raw_twin(src, index, sampler, props);
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle_at(self.cur, index, sampler, per_lane, props, bounded);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let n = self.register_sampler(words, props.0 & 0x8000 != 0)?;
                Ok(self.s.sampler_handle(self.cur, n))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { .. } if self.root_copy.is_some() => self.root_copy.ok_or("no copy"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let phi = self.descriptor_phi(*block, args, sampler, 8)?;
                let (index, bounded) = self.raw_twin(src, phi, sampler, props);
                Ok(self
                    .s
                    .heap_handle_at(self.cur, index, sampler, false, props, bounded))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                let (index, bounded) = self.raw_twin(src, index, sampler, props);
                Ok(self
                    .s
                    .heap_handle_at(self.cur, index, sampler, false, props, bounded))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                let (index, bounded) = self.raw_twin(src, index, sampler, props);
                Ok(self
                    .s
                    .heap_handle_at(self.cur, index, sampler, true, props, bounded))
            }
        }
    }

    /// The heap index to read descriptor `src` at, `index` being the title's:
    /// for a buffer read as raw bytes, through a table or picked from the
    /// heap itself (or picked and read as a constant buffer), the host's raw
    /// twin of that slot ([`super::super::shader::raw_views`]), whose reads end where
    /// the view does. Everything else (textures, typed buffers, tables'
    /// constant buffers) stays in place. And whether it is a twin's (inside
    /// the host's heap).
    ///
    /// Tables too: a view that does not begin on 16 bytes cannot be raw, and
    /// a pixel program of the main pass (3711fdad456538a1, stopped at in the
    /// device losses of runs n03 and n04) reads a structured one of 8 byte
    /// elements at 8 as raw bytes per lane.
    pub(super) fn raw_twin(
        &mut self,
        src: &Source,
        index: V,
        sampler: bool,
        props: (u32, u32),
    ) -> (V, bool) {
        // Raw and constant buffers (DXIL resource kinds 11 and 13).
        const RAW: u32 = 11;
        const CONSTANT: u32 = 13;
        let first = super::super::shader::raw_views();
        let picked = |leaf: &&Source| {
            let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = leaf else {
                return false;
            };
            self.scalar
                .get(load)
                .and_then(|a| self.x.native.layout.get(a.param))
                .is_some_and(|p| {
                    p.root == RootType::ResourceHeap
                        || (p.root == RootType::Table && props.0 & 0xFF == RAW)
                })
        };
        if first == 0
            || sampler
            || !matches!(props.0 & 0xFF, RAW | CONSTANT)
            || !src.leaves().iter().all(picked)
        {
            return (index, false);
        }
        let c = self.cur;
        let (last, first) = (self.s.m.i32(first - 1), self.s.m.i32(first));
        let i32t = self.s.t.i32;
        // (As `dx.op.binary` UMin, see `heap_handle`.)
        let index = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(index, Tag::Clamp);
        (self.s.m.bin(c, Bin::Or, index, first), true)
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    pub(super) fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?,
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// Registers an immediate sampler constant and returns its slot index: a
    /// constant used with and without comparison takes one slot for each.
    pub(super) fn register_sampler(&mut self, words: &[u32], cmp: bool) -> Result<u32, Why> {
        let words: [u32; 4] = words
            .get(..4)
            .and_then(|w| w.try_into().ok())
            .ok_or("a sampler constant")?;
        let slot = self
            .samplers
            .iter()
            .enumerate()
            .position(|(n, w)| *w == words && (self.s.cmp_samplers >> n & 1 != 0) == cmp);
        let n = match slot {
            Some(n) => n,
            None => {
                let n = self.samplers.len();
                if n >= u64::BITS as usize {
                    return Err("more than 64 immediate sampler slots");
                }
                self.samplers.push(words);
                self.s.cmp_samplers |= u64::from(cmp) << n;
                n
            }
        };
        Ok(n as u32)
    }

    /// Resolves a control-flow phi of immediate sampler constants into either a
    /// single static sampler register (`One`) or a uniform `i32` phi index over
    /// `regs` (`Many`) for branch dispatch at the sample site.
    pub(super) fn sampler_phi_choice(
        &mut self,
        block: usize,
        args: &[Source],
        cmp: bool,
        depth: u32,
    ) -> Result<(Option<V>, Vec<u32>), Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let mut distinct: Vec<[u32; 4]> = Vec::new();
        self.collect_constant_samplers(block, args, depth, &mut distinct)?;
        if distinct.is_empty() {
            return Err(WHY);
        }
        let mut regs = Vec::with_capacity(distinct.len());
        for w in &distinct {
            regs.push(self.register_sampler(w, cmp)?);
        }
        if regs.len() == 1 {
            return Ok((None, regs));
        }
        let idx = self.sampler_index_phi(block, args, 0, &distinct, depth)?;
        Ok((Some(idx), regs))
    }

    pub(super) fn collect_constant_samplers(
        &self,
        block: usize,
        args: &[Source],
        depth: u32,
        distinct: &mut Vec<[u32; 4]>,
    ) -> Result<(), Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            match arg {
                Source::Constant(w) if w.len() >= 4 => {
                    let k: [u32; 4] = w[..4].try_into().unwrap();
                    if !distinct.contains(&k) {
                        distinct.push(k);
                    }
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.collect_constant_samplers(*inner, inner_args, depth - 1, distinct)?;
                }
                _ => return Err(WHY),
            }
        }
        Ok(())
    }

    pub(super) fn sampler_index_phi(
        &mut self,
        block: usize,
        args: &[Source],
        lower: u32,
        distinct: &[[u32; 4]],
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let idx = match arg {
                Source::Constant(w) if w.len() >= 4 => {
                    let k: [u32; 4] = w[..4].try_into().unwrap();
                    let pos = distinct.iter().position(|d| *d == k).ok_or(WHY)? as u32;
                    self.s.m.i32(lower + pos)
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.sampler_index_phi(*inner, inner_args, lower, distinct, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((idx, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block. 0 for a constant buffer view (its mark is no stride).
    pub(super) fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let entry = self.slot_entry(src)?;
        Ok(entry.map(|stride| {
            let c = self.cur;
            let constants = self.s.m.i32(super::super::shader::SLOT_CONSTANTS);
            let zero = self.s.m.i32(0);
            let marked = self.s.m.cmp(c, pred::EQ, stride, constants);
            self.s.m.select(c, marked, zero, stride)
        }))
    }

    /// As [`Self::slot_stride`], with a constant buffer view's mark
    /// ([`super::super::shader::SLOT_CONSTANTS`]) kept.
    pub(super) fn slot_entry(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let word = if let Some((slot,srv))=self.native_metadata_slot(src,false)? {
            let two=self.s.m.i32(2);
            let at=self.s.m.bin(self.cur,Bin::Shl,slot,two);
            let h=self.s.root_srv_handle(srv);
            Some(self.raw_dwords(h,at,1)[0])
        } else { self.slot_word(src,false)? };
        Ok(word.map(|word| {
            let bits = self.s.m.i32(super::super::shader::VIEW_STRIDE_BITS);
            self.s.m.bin(self.cur, Bin::And, word, bits)
        }))
    }

    /// Whether the typed buffer view `src` names is one of an integer format,
    /// and whether a signed one (`ResourceHeap` or `Table`).
    pub(super) fn integer_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let word = if let Some((slot, srv)) = self.native_metadata_slot(src, true)? {
            let two = self.s.m.i32(2);
            let at = self.s.m.bin(self.cur, Bin::Shl, slot, two);
            let h = self.s.root_srv_handle(srv);
            Some(self.raw_dwords(h, at, 1)[0])
        } else { self.slot_word(src, true)? };
        let Some(word) = word else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [
            super::super::shader::VIEW_INTEGER,
            super::super::shader::VIEW_SIGNED,
        ]
        .map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Ok(Some((int, signed)))
    }

    /// The host's word for the buffer view `src` names: its stride and
    /// format kind ([`super::super::shader::SLOT_STRIDES`] for `ResourceHeap`,
    /// [`super::super::shader::SLOT_TABLE_STRIDES`] for `Table` when `allow_table`).
    pub(super) fn slot_word(&mut self, src: &Source, allow_table: bool) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let srv_slot = match self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .map(|p| p.root)
        {
            Some(RootType::ResourceHeap) => super::super::shader::SLOT_STRIDES,
            Some(RootType::Table) if allow_table => super::super::shader::SLOT_TABLE_STRIDES,
            _ => return Ok(None),
        };
        let key = (self.cur, *load, *first);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(Some(v));
        }
        let c = self.cur;
        let slot = self.heap_index(*load, *first, false)?;
        // Inside the table whatever the index (lanes that do not run
        // compute one too): a root view has no bounds of its own.
        let last = self.s.m.i32(super::super::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(srv_slot);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        let v = self.as_int(f);
        self.strides.insert(key, v);
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    pub(super) fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    pub(super) fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let key = (self.cur, load, first, sampler);
        if let Some(&index) = self.fetched_indices.get(&key) {
            return Ok(index);
        }
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = self.x.native.layout.get(a.param).map(|p| p.root);
        match root {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        let index = self.s.m.bin(c, Bin::LShr, at, shift);
        let index = self.descriptor_index(root, sampler, index);
        self.fetched_indices.insert(key, index);
        Ok(index)
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    pub(super) fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let key = (self.cur, load, first, sampler);
        if let Some(&index) = self.heap_indices.get(&key) {
            return Ok(index);
        }
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        let root = self.x.native.layout.get(a.param).map(|p| p.root);
        match root {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        let index = self.s.m.bin(c, Bin::LShr, addr, shift);
        let index = self.descriptor_index(root, sampler, index);
        self.heap_indices.insert(key, index);
        Ok(index)
    }

    /// Only a view picked directly from the guest heap is logical. Tables
    /// have already been snapshotted into host slots, and samplers keep
    /// their separate heap. Resolve at each leaf, before descriptor phis
    /// or per-lane choices merge potentially different source kinds.
    fn descriptor_index(&mut self, root: Option<RootType>, sampler: bool, index: V) -> V {
        if !sampler && root == Some(RootType::ResourceHeap) && super::super::guest_view_mapping() {
            self.s.guest_view_index(self.cur, index)
        } else {
            index
        }
    }
}
