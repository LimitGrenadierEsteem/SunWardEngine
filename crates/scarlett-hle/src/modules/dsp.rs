//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Native CPU partitioned convolution supports the explicitly declared PC
//! PCM-IR format. The original guest's partitioned spectrum layout is still
//! unknown, so the legacy path remains silent until that format is verified.
//! Set SCARLETT_DSP_IR_FORMAT=pcm-interleaved-v1 only for known PCM fixtures;
//! do not enable it for an unmodified console title.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;

mod convolution;
use convolution::PcmConvolver;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    pcm: Option<PcmStream>,
}

struct PcmStream {
    filter: PcmConvolver,
    input: Vec<f32>,
    output: Vec<f32>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    static PCM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let pcm = *PCM.get_or_init(|| {
        std::env::var("SCARLETT_DSP_IR_FORMAT").is_ok_and(|v| v == "pcm-interleaved-v1")
    });
    activate_with_format(dsp, desc, status, stream, pcm)
}

fn activate_with_format(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
    pcm: bool,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let ir_floats = desc.ir_floats;
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        pcm,
        "audio DSP stream activated"
    );
    let pcm = if pcm && kind == CONVOLUTION {
        // This is a declared PC layout, not a heuristic for a guest spectrum.
        // Unsupported options must not be interpreted as PCM coefficients.
        let len = desc.ir_floats as usize;
        let ir = desc.ir;
        if options != 0 || ir.is_null() || !ir.is_aligned()
            || !PcmConvolver::supports(frames as usize, channels as usize, len) {
            return E_INVALIDARG;
        }
        // SAFETY: the explicit PCM contract requires len readable f32 samples.
        let ir = unsafe { std::slice::from_raw_parts(ir, len) };
        let Some(filter) = PcmConvolver::new(frames as usize, channels as usize, ir) else {
            return E_INVALIDARG;
        };
        let samples = (frames * channels) as usize;
        Some(PcmStream { filter, input: vec![0.0; samples], output: vec![0.0; samples] })
    } else {
        None
    };
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        pcm,
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Completes a CPU convolution block, retaining history and overlap.
/// Unverified guest formats still use the legacy silent compatibility path.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    if let Some(pcm) = &mut stream.pcm {
        let samples = pcm.input.len();
        if command.input.is_null() {
            pcm.input.fill(0.0);
        } else {
            if !command.input.is_aligned() {
                return E_INVALIDARG;
            }
            // Copy before writing: exact in-place input/output is supported.
            // SAFETY: the caller supplies one readable PCM block.
            unsafe { std::ptr::copy(command.input, pcm.input.as_mut_ptr(), samples) };
        }
        if !command.output.is_null() && !command.output.is_aligned() {
            return E_INVALIDARG;
        }
        pcm.filter.process(&pcm.input, &mut pcm.output, command.gains);
        if !command.output.is_null() {
            // SAFETY: the caller supplies one writable PCM block.
            unsafe { std::ptr::copy(pcm.output.as_ptr(), command.output, samples) };
        }
    } else if !command.output.is_null() {
        let samples = (stream.frames * stream.channels) as usize;
        // SAFETY: the title's output buffer holds one block of the stream.
        unsafe { std::ptr::write_bytes(command.output, 0, samples) };
    }
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

// Keep the command/status ABI and exact function addresses for patched imports.
pub use XDspActivate as PcDsActivate;
pub use XDspConnectWithMaximumStreamLimit as PcDsConnectWithMaximumStreamLimit;
pub use XDspDeactivate as PcDsDeactivate;
pub use XDspDisconnect as PcDsDisconnect;
pub use XDspSubmitCommand as PcDsSubmitCommand;

/// Runtime import facade for native PCM convolution and the legacy fallback.
pub(crate) fn pc_module() -> HleModule {
    HleModule {
        name: "pc-dsp-compat",
        dlls: &["pcds.dll"],
        exports: vec![
            hle_export!(PcDsConnectWithMaximumStreamLimit),
            hle_export!(PcDsDisconnect),
            hle_export!(PcDsActivate),
            hle_export!(PcDsDeactivate),
            hle_export!(PcDsSubmitCommand),
        ],
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_pcm_convolution_handles_in_place_blocks_and_tickets() {
        let mut base = vec![0u8; 0x10000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(
            base.as_mut_ptr().cast(), 0x10000, 4, 1, 1, &mut dsp), S_OK);
        let mut ir = vec![0.0; 514];
        ir[0] = 1.0;
        ir[513] = 0.5;
        let mut desc = StreamDesc {
            kind: CONVOLUTION, options: 2, frames: 512, channels: 1,
            ir_floats: ir.len() as u32, ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(activate_with_format(dsp, &desc, &mut status, &mut stream, true), E_INVALIDARG);
        desc.options = 0;
        assert_eq!(activate_with_format(dsp, &desc, &mut status, &mut stream, true), S_OK);
        let mut buffer = vec![0.0f32; 512];
        buffer[0] = 1.0;
        let command = Command {
            gains: [0.5, 1.0], input: buffer.as_ptr(),
            output: buffer.as_mut_ptr(), reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        assert_eq!(ticket, 1);
        assert!((buffer[0] - 0.5).abs() < 0.0005);
        buffer.fill(0.0);
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        assert_eq!(ticket, 2);
        assert!((buffer[1] - 0.25).abs() < 0.0005);
        assert_eq!(unsafe { (*status).completed }, ticket);
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(activate_with_format(dsp, &desc, &mut status, &mut stream, false), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}

