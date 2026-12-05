//! CPU uniform partitioned overlap-add convolution for PCM IR v1.
//! Interleaved float samples; one independent impulse response per channel.
//! All FFT plans, histories and scratch are allocated during activation.
use std::f32::consts::TAU;

const MAX_TAPS: usize = 262_144;

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}
impl Complex {
    fn mul(self, b: Self) -> Self {
        Self { re: self.re * b.re - self.im * b.im, im: self.re * b.im + self.im * b.re }
    }
}

struct Fft {
    order: Vec<usize>,
    roots: Vec<Complex>,
}
impl Fft {
    fn new(n: usize) -> Self {
        let shift = usize::BITS - n.trailing_zeros();
        let order = (0..n).map(|i| i.reverse_bits() >> shift).collect();
        let roots = (0..n / 2).map(|i| {
            let (im, re) = (-TAU * i as f32 / n as f32).sin_cos();
            Complex { re, im }
        }).collect();
        Self { order, roots }
    }

    fn transform(&self, x: &mut [Complex], inverse: bool) {
        let n = x.len();
        for (i, &j) in self.order.iter().enumerate() {
            if i < j { x.swap(i, j); }
        }
        let mut width = 2;
        while width <= n {
            let half = width / 2;
            let stride = n / width;
            for base in (0..n).step_by(width) {
                for j in 0..half {
                    let mut w = self.roots[j * stride];
                    if inverse { w.im = -w.im; }
                    let a = x[base + j];
                    let b = x[base + j + half].mul(w);
                    x[base + j] = Complex { re: a.re + b.re, im: a.im + b.im };
                    x[base + j + half] = Complex { re: a.re - b.re, im: a.im - b.im };
                }
            }
            width *= 2;
        }
        if inverse {
            let scale = 1.0 / n as f32;
            for v in x { v.re *= scale; v.im *= scale; }
        }
    }
}

struct Channel {
    kernels: Vec<Complex>,
    history: Vec<Complex>,
    overlap: Vec<f32>,
}

pub(super) struct PcmConvolver {
    block: usize,
    parts: usize,
    head: usize,
    fft: Fft,
    channels: Vec<Channel>,
    input_fft: Vec<Complex>,
    accum: Vec<Complex>,
}

impl PcmConvolver {
    pub(super) fn supports(block: usize, channels: usize, ir_floats: usize) -> bool {
        matches!(block, 512 | 1024) && matches!(channels, 1 | 2)
            && ir_floats != 0 && ir_floats.is_multiple_of(channels)
            && ir_floats / channels <= MAX_TAPS
    }

    pub(super) fn new(block: usize, channels: usize, ir: &[f32]) -> Option<Self> {
        if !Self::supports(block, channels, ir.len()) || ir.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let taps = ir.len() / channels;
        let parts = taps.div_ceil(block);
        let n = block * 2;
        let fft = Fft::new(n);
        let mut states = Vec::with_capacity(channels);
        for ch in 0..channels {
            let mut kernels = vec![Complex::default(); parts * n];
            for part in 0..parts {
                let segment = &mut kernels[part * n..(part + 1) * n];
                let begin = part * block;
                let count = block.min(taps - begin);
                for i in 0..count {
                    segment[i].re = ir[(begin + i) * channels + ch];
                }
                fft.transform(segment, false);
            }
            states.push(Channel {
                kernels,
                history: vec![Complex::default(); parts * n],
                overlap: vec![0.0; block],
            });
        }
        Some(Self { block, parts, head: 0, fft, channels: states,
            input_fft: vec![Complex::default(); n], accum: vec![Complex::default(); n] })
    }

    /// Interleaved PCM; output gain is applied after convolution, including
    /// the previous block's tail. Invalid input samples/gains become silence.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let channels = self.channels.len();
        assert_eq!(input.len(), self.block * channels);
        assert_eq!(output.len(), input.len());
        let n = self.block * 2;
        for (ch, state) in self.channels.iter_mut().enumerate() {
            self.input_fft.fill(Complex::default());
            for i in 0..self.block {
                let value = input[i * channels + ch];
                self.input_fft[i].re = if value.is_finite() { value } else { 0.0 };
            }
            self.fft.transform(&mut self.input_fft, false);
            state.history[self.head * n..(self.head + 1) * n]
                .copy_from_slice(&self.input_fft);
            self.accum.fill(Complex::default());
            for part in 0..self.parts {
                let slot = (self.head + self.parts - part) % self.parts;
                let x = &state.history[slot * n..(slot + 1) * n];
                let h = &state.kernels[part * n..(part + 1) * n];
                for ((sum, &x), &h) in self.accum.iter_mut().zip(x).zip(h) {
                    let v = x.mul(h);
                    sum.re += v.re;
                    sum.im += v.im;
                }
            }
            self.fft.transform(&mut self.accum, true);
            let gain = if gains[ch].is_finite() { gains[ch] } else { 0.0 };
            for i in 0..self.block {
                let value = (self.accum[i].re + state.overlap[i]) * gain;
                output[i * channels + ch] = if value.is_finite() { value } else { 0.0 };
                let tail = self.accum[i + self.block].re;
                state.overlap[i] = if tail.is_finite() { tail } else { 0.0 };
            }
        }
        self.head = (self.head + 1) % self.parts;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const B: usize = 512;

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 0.0005, "{actual} != {expected}");
    }

    #[test]
    fn impulse_and_delayed_partition_survive_block_boundaries() {
        let mut ir = vec![0.0; B + 3];
        ir[0] = 0.75;
        ir[B - 1] = -0.25;
        ir[B + 2] = 0.5;
        let mut c = PcmConvolver::new(B, 1, &ir).unwrap();
        let mut input = vec![0.0; B];
        let mut output = vec![0.0; B];
        input[1] = 1.0;
        c.process(&input, &mut output, [1.0; 2]);
        close(output[1], 0.75);
        input.fill(0.0);
        c.process(&input, &mut output, [1.0; 2]);
        close(output[0], -0.25);
        close(output[3], 0.5);
        for (i, &v) in output.iter().enumerate() {
            if i != 0 && i != 3 { close(v, 0.0); }
        }
        c.process(&input, &mut output, [1.0; 2]);
        for v in output { close(v, 0.0); }
    }

    #[test]
    fn stereo_channels_and_gains_are_independent() {
        let mut c = PcmConvolver::new(B, 2, &[1.0, 0.25]).unwrap();
        let mut input = vec![0.0; 2 * B];
        input[0] = 0.5;
        input[1] = 1.0;
        let mut output = vec![0.0; 2 * B];
        c.process(&input, &mut output, [0.5, 2.0]);
        close(output[0], 0.25);
        close(output[1], 0.5);
        for &v in &output[2..] { close(v, 0.0); }
    }

    #[test]
    fn matches_direct_fir_for_multiple_blocks_and_partitions() {
        let taps = B * 2 + 11;
        let ir: Vec<_> = (0..taps).map(|i| ((i * 13 % 37) as f32 - 18.0) / 4000.0).collect();
        let input: Vec<_> = (0..B * 5).map(|i| ((i * 7 % 23) as f32 - 11.0) / 20.0).collect();
        let mut c = PcmConvolver::new(B, 1, &ir).unwrap();
        let mut out = vec![0.0; input.len()];
        for (x, y) in input.chunks(B).zip(out.chunks_mut(B)) { c.process(x, y, [1.0; 2]); }
        for i in 0..input.len() {
            let expected: f32 = (0..taps.min(i + 1)).map(|k| ir[k] * input[i - k]).sum();
            close(out[i], expected);
        }
    }

    #[test]
    fn invalid_formats_are_rejected() {
        assert!(PcmConvolver::new(B, 2, &[1.0]).is_none());
        assert!(PcmConvolver::new(B, 1, &[f32::NAN]).is_none());
        assert!(PcmConvolver::new(B, 1, &[]).is_none());
        assert!(!PcmConvolver::supports(B, 1, MAX_TAPS + 1));
    }
}
