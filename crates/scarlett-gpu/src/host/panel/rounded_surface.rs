//! CPU-only presentation of the existing monitor canvas as a rounded layer.
//! The source is GDI BGRX: its fourth byte is not trusted as alpha. The complete
//! background, text and graphs share one final antialiased silhouette.

use super::super::presentation::Frame;

const MAX_SIDE: usize = 4096;
const CORNER_RADIUS: f64 = 10.5;

#[repr(C)]
#[derive(Clone, Copy)]
struct BitmapHeader {
    size: u32, width: i32, height: i32, planes: u16, bit_count: u16,
    compression: u32, image_bytes: u32, x_pixels_per_meter: i32,
    y_pixels_per_meter: i32, colors_used: u32, colors_important: u32,
}

fn top_down(header: BitmapHeader, width: usize, height: usize) -> Option<bool> {
    if header.size < 40 || header.width <= 0 || header.width as usize != width
        || header.height.checked_abs()? as usize != height
        || header.planes != 1 || header.bit_count != 32 || header.compression != 0
    {
        return None;
    }
    Some(header.height < 0)
}

#[derive(Clone, Copy)]
struct SourceImage<'a> {
    bytes: &'a [u8],
    width: usize,
    capacity_height: usize,
    card_height: usize,
    top_down: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Geometry {
    card_width: usize,
    card_height: usize,
    source_x: i32,
    source_y: i32,
}

fn geometry(source_width: usize, source_height: usize, card_source_height: usize,
    frame: &Frame) -> Option<Geometry>
{
    if source_width == 0 || source_width > MAX_SIDE || source_height == 0
        || source_height > MAX_SIDE || card_source_height == 0
        || card_source_height > source_height || frame.card_width <= 0
        || frame.card_height <= 0 || frame.width <= 0 || frame.height <= 0
        || frame.draw_x > 0 || frame.draw_y > 0
    {
        return None;
    }
    let card_width = frame.card_width as usize;
    let card_height = frame.card_height as usize;
    if card_width > source_width || card_height > card_source_height {
        return None;
    }
    let source_x = frame.draw_x.checked_neg()?;
    let source_y = frame.draw_y.checked_neg()?;
    if source_x.checked_add(frame.width)? > frame.card_width
        || source_y.checked_add(frame.height)? > frame.card_height
    {
        return None;
    }
    Some(Geometry { card_width, card_height, source_x, source_y })
}

fn pixel(source: SourceImage<'_>, x: usize, y: usize) -> u32 {
    let row = if source.top_down { y } else { source.capacity_height - 1 - y };
    let index = (row * source.width + x) * 4;
    u32::from_le_bytes([source.bytes[index], source.bytes[index + 1], source.bytes[index + 2], 0])
}

fn interpolate(a: u32, b: u32, c: u32, d: u32, wx: u32, wy: u32) -> u32 {
    let mut result = 0;
    for shift in [0, 8, 16] {
        let top = ((a >> shift) & 255) * (256 - wx) + ((b >> shift) & 255) * wx;
        let bottom = ((c >> shift) & 255) * (256 - wx) + ((d >> shift) & 255) * wx;
        result |= ((top * (256 - wy) + bottom * wy + 32768) >> 16) << shift;
    }
    result
}

fn corner_alpha(x: usize, y: usize, width: usize, height: usize,
    radius: f64, opacity: u8) -> u32
{
    let px = x as f64 + 0.5;
    let py = y as f64 + 0.5;
    let w = width as f64;
    let h = height as f64;
    if radius <= 0.0 || (px >= radius && px <= w - radius)
        || (py >= radius && py <= h - radius)
    {
        return u32::from(opacity);
    }
    let center_x = if px < radius { radius } else { w - radius };
    let center_y = if py < radius { radius } else { h - radius };
    let dx = px - center_x;
    let dy = py - center_y;
    let distance = (dx * dx + dy * dy).sqrt() - radius;
    ((0.5 - distance).clamp(0.0, 1.0) * f64::from(opacity)).round() as u32
}

fn premultiply(color: u32, alpha: u32) -> u32 {
    let b = ((color & 255) * alpha + 127) / 255;
    let g = (((color >> 8) & 255) * alpha + 127) / 255;
    let r = (((color >> 16) & 255) * alpha + 127) / 255;
    (alpha << 24) | (r << 16) | (g << 8) | b
}

/// Writes the full fitted card. The source may have a taller backing canvas,
/// but `card_height` describes only the selected layout's painted top rows.
/// Window clipping is applied later by ULW's source point and viewport size.
fn render_bgrx(source: SourceImage<'_>, width: usize, height: usize,
    opacity: u8, output: &mut [u32]) -> bool
{
    let source_width = source.width;
    let source_height = source.card_height;
    if source_width == 0 || source_width > MAX_SIDE || source.capacity_height == 0
        || source.capacity_height > MAX_SIDE || source_height == 0
        || source_height > source.capacity_height || width == 0 || height == 0
        || width > source_width || height > source_height
        || source.bytes.len() < source_width * source.capacity_height * 4
        || output.len() != width * height
    {
        return false;
    }
    let scale = (width as f64 / source_width as f64)
        .min(height as f64 / source_height as f64);
    let radius = (CORNER_RADIUS * scale).min(width.min(height) as f64 / 2.0);
    let exact = width == source_width && height == source_height;
    for y in 0..height {
        let sy = ((y as f64 + 0.5) * source_height as f64 / height as f64 - 0.5)
            .clamp(0.0, (source_height - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(source_height - 1);
        let wy = ((sy - y0 as f64) * 256.0).round() as u32;
        for x in 0..width {
            let alpha = corner_alpha(x, y, width, height, radius, opacity);
            let index = y * width + x;
            if alpha == 0 {
                output[index] = 0;
                continue;
            }
            let color = if exact {
                pixel(source, x, y)
            } else {
                let sx = ((x as f64 + 0.5) * source_width as f64 / width as f64 - 0.5)
                    .clamp(0.0, (source_width - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(source_width - 1);
                let wx = ((sx - x0 as f64) * 256.0).round() as u32;
                interpolate(pixel(source, x0, y0), pixel(source, x1, y0),
                    pixel(source, x0, y1), pixel(source, x1, y1), wx, wy)
            };
            output[index] = premultiply(color, alpha);
        }
    }
    true
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    pub(super) type Handle = *mut c_void;

    #[repr(C)]
    pub(super) struct Point { pub x: i32, pub y: i32 }
    #[repr(C)]
    pub(super) struct Size { pub cx: i32, pub cy: i32 }
    #[repr(C)]
    pub(super) struct Rect { pub left: i32, pub top: i32, pub right: i32, pub bottom: i32 }
    #[repr(C)]
    pub(super) struct Blend { pub operation: u8, pub flags: u8, pub alpha: u8, pub format: u8 }
    #[repr(C)]
    pub(super) struct BitmapInfo {
        pub size: u32, pub width: i32, pub height: i32, pub planes: u16,
        pub bit_count: u16, pub compression: u32, pub image_bytes: u32,
        pub x_pixels_per_meter: i32, pub y_pixels_per_meter: i32,
        pub colors_used: u32, pub colors_important: u32, pub color: u32,
    }
    #[link(name = "gdi32")]
    unsafe extern "system" {
        pub(super) fn CreateCompatibleDC(dc: Handle) -> Handle;
        pub(super) fn CreateDIBSection(dc: Handle, info: *const BitmapInfo, usage: u32,
            bits: *mut *mut c_void, section: Handle, offset: u32) -> Handle;
        pub(super) fn SelectObject(dc: Handle, object: Handle) -> Handle;
        pub(super) fn DeleteObject(object: Handle) -> i32;
        pub(super) fn DeleteDC(dc: Handle) -> i32;
        pub(super) fn GdiFlush() -> i32;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        pub(super) fn GetClientRect(window: Handle, rectangle: *mut Rect) -> i32;
        pub(super) fn ClientToScreen(window: Handle, point: *mut Point) -> i32;
        pub(super) fn UpdateLayeredWindow(window: Handle, destination_dc: Handle,
            position: *const Point, size: *const Size, source_dc: Handle,
            source: *const Point, color_key: u32, blend: *const Blend, flags: u32) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn GetLastError() -> u32;
        pub(super) fn SetLastError(error: u32);
    }
}

/// Preserve the original Win32 BOOL contract while excluding the game window's
/// frame/title bar. Separate field references avoid assuming the caller's RECT
/// layout; failed queries leave all four caller coordinates unchanged.
#[cfg(windows)]
pub(super) fn client_rect_in_screen(window: usize, left: &mut i32, top: &mut i32,
    right: &mut i32, bottom: &mut i32) -> i32
{
    let mut area = win32::Rect { left: 0, top: 0, right: 0, bottom: 0 };
    // SAFETY: every output points to a live, correctly aligned local structure.
    // Win32 validates the opaque window handle; no caller pointer is dereferenced.
    unsafe {
        win32::SetLastError(0);
        if win32::GetClientRect(window as win32::Handle, &mut area) == 0 { return 0; }
        let mut first = win32::Point { x: area.left, y: area.top };
        let mut last = win32::Point { x: area.right, y: area.bottom };
        if win32::ClientToScreen(window as win32::Handle, &mut first) == 0
            || win32::ClientToScreen(window as win32::Handle, &mut last) == 0 { return 0; }
        if last.x <= first.x || last.y <= first.y {
            win32::SetLastError(87);
            return 0;
        }
        (*left, *top, *right, *bottom) = (first.x, first.y, last.x, last.y);
    }
    1
}

/// The DIB keeps the complete fitted card, not the varying animation viewport.
/// Its handles therefore stay stable throughout a slide unless the game resizes.
#[cfg(windows)]
pub(super) struct Surface {
    dc: win32::Handle,
    bitmap: win32::Handle,
    previous_bitmap: win32::Handle,
    pixels: *mut u32,
    width: usize,
    height: usize,
    last_error: u32,
}

#[cfg(windows)]
impl Default for Surface {
    fn default() -> Self {
        Self { dc: std::ptr::null_mut(), bitmap: std::ptr::null_mut(),
            previous_bitmap: std::ptr::null_mut(), pixels: std::ptr::null_mut(),
            width: 0, height: 0, last_error: 0 }
    }
}

#[cfg(windows)]
impl Surface {
    pub(super) fn last_error(&self) -> u32 { self.last_error }

    fn failed(&mut self, fallback: u32) -> bool {
        // SAFETY: GetLastError has no pointer or lifetime preconditions.
        let error = unsafe { win32::GetLastError() };
        self.last_error = if error == 0 { fallback } else { error };
        false
    }

    fn prepare(&mut self, width: usize, height: usize) -> bool {
        if !self.bitmap.is_null() && self.width == width && self.height == height {
            return true;
        }
        // SAFETY: all handles below are owned by this thread-confined surface.
        unsafe {
            if self.dc.is_null() {
                win32::SetLastError(0);
                self.dc = win32::CreateCompatibleDC(std::ptr::null_mut());
                if self.dc.is_null() { return self.failed(8); }
            }
            let info = win32::BitmapInfo {
                size: 40, width: width as i32, height: -(height as i32),
                planes: 1, bit_count: 32, compression: 0, image_bytes: 0,
                x_pixels_per_meter: 0, y_pixels_per_meter: 0,
                colors_used: 0, colors_important: 0, color: 0,
            };
            let mut bits = std::ptr::null_mut();
            win32::SetLastError(0);
            let bitmap = win32::CreateDIBSection(self.dc, &info, 0, &mut bits,
                std::ptr::null_mut(), 0);
            if bitmap.is_null() || bits.is_null() {
                let failed = self.failed(8);
                if !bitmap.is_null() { win32::DeleteObject(bitmap); }
                return failed;
            }
            win32::SetLastError(0);
            let previous = win32::SelectObject(self.dc, bitmap);
            if previous.is_null() || previous as isize == -1 {
                let failed = self.failed(8);
                win32::DeleteObject(bitmap);
                return failed;
            }
            if self.previous_bitmap.is_null() { self.previous_bitmap = previous; }
            if !self.bitmap.is_null() { win32::DeleteObject(self.bitmap); }
            self.bitmap = bitmap;
            self.pixels = bits.cast();
            self.width = width;
            self.height = height;
        }
        true
    }

    /// `source` must point to a live, fully painted 32-bit GDI BGRX canvas of
    /// source_width * source_capacity_height pixels. `bitmap_info` must point
    /// to its live BITMAPINFO header (at least 40 bytes). The caller must not
    /// mutate either buffer until this synchronous copy/upload has returned.
    pub(super) unsafe fn present(&mut self, window: usize, source: *const u8,
        bitmap_info: *const u8,
        source_width: usize, source_capacity_height: usize, card_source_height: usize,
        frame: &Frame, opacity: u8) -> bool
    {
        self.last_error = 0;
        let Some(shape) = geometry(source_width, source_capacity_height, card_source_height, frame)
            .filter(|_| window != 0 && !source.is_null() && !bitmap_info.is_null()) else {
            self.last_error = 87;
            return false;
        };
        // SAFETY: the caller provides a complete native BITMAPINFO header;
        // unaligned read also accommodates packed SDK wrapper structures.
        let header = unsafe { std::ptr::read_unaligned(bitmap_info.cast::<BitmapHeader>()) };
        let Some(top_down) = top_down(header, source_width, source_capacity_height) else {
            self.last_error = 87;
            return false;
        };
        if !self.prepare(shape.card_width, shape.card_height) { return false; }
        // The legacy canvas can contain batched GDI text drawing. Complete
        // those writes on this same worker before reading its DIB with the CPU.
        let flushed = unsafe { win32::SetLastError(0); win32::GdiFlush() };
        if flushed == 0 { return self.failed(31); }
        // SAFETY: caller provides the source canvas; checked geometry bounds
        // the selected rows. prepare owns an equally sized, 32-bit-aligned DIB.
        let bytes = unsafe { std::slice::from_raw_parts(source, source_width * source_capacity_height * 4) };
        let input = SourceImage { bytes, width: source_width,
            capacity_height: source_capacity_height, card_height: card_source_height, top_down };
        let output = unsafe { std::slice::from_raw_parts_mut(self.pixels, self.width * self.height) };
        if !render_bgrx(input, self.width, self.height, opacity, output) {
            self.last_error = 87;
            return false;
        }
        let destination = win32::Point { x: frame.x, y: frame.y };
        let viewport = win32::Size { cx: frame.width, cy: frame.height };
        let origin = win32::Point { x: shape.source_x, y: shape.source_y };
        let blend = win32::Blend { operation: 0, flags: 0, alpha: 255, format: 1 };
        // SAFETY: owned DC/DIB remain live for the complete synchronous upload.
        // ULW_ALPHA consumes premultiplied BGRA, not GDI's unreliable alpha byte.
        let uploaded = unsafe {
            win32::SetLastError(0);
            win32::UpdateLayeredWindow(window as win32::Handle, std::ptr::null_mut(),
                &destination, &viewport, self.dc, &origin, 0, &blend, 2)
        };
        if uploaded == 0 { self.failed(31) } else { true }
    }
}

#[cfg(windows)]
impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: restore the stock selection before deleting the owned bitmap.
        unsafe {
            if !self.dc.is_null() && !self.previous_bitmap.is_null() {
                win32::SelectObject(self.dc, self.previous_bitmap);
            }
            if !self.bitmap.is_null() { win32::DeleteObject(self.bitmap); }
            if !self.dc.is_null() { win32::DeleteDC(self.dc); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas(width: usize, height: usize, color: u32) -> Vec<u8> {
        color.to_le_bytes().repeat(width * height)
    }

    fn image(bytes: &[u8], width: usize, height: usize) -> SourceImage<'_> {
        SourceImage { bytes, width, capacity_height: height, card_height: height, top_down: true }
    }

    fn frame() -> Frame {
        Frame { x: -300, y: -200, width: 80, height: 60, draw_x: 0, draw_y: 0,
            card_width: 80, card_height: 60 }
    }

    #[test]
    fn rounded_mask_covers_background_and_content_without_backdrop() {
        let source = canvas(80, 60, 0x00f0_c080); // Real GDI text may leave alpha zero.
        let mut output = vec![0xdead_beef; 80 * 60];
        assert!(render_bgrx(image(&source, 80, 60), 80, 60, 224, &mut output));
        for index in [0, 79, 59 * 80, 60 * 80 - 1] { assert_eq!(output[index], 0); }
        assert_eq!(output[30 * 80 + 40] >> 24, 224);
        assert!(output[..10 * 80].iter().any(|pixel| (1..224).contains(&(pixel >> 24))));
        for pixel in output {
            let alpha = pixel >> 24;
            assert!((pixel & 255) <= alpha);
            assert!(((pixel >> 8) & 255) <= alpha);
            assert!(((pixel >> 16) & 255) <= alpha);
        }
    }

    #[test]
    fn source_alpha_is_not_used_as_a_gdi_mask() {
        let low = canvas(40, 40, 0x0010_80e0);
        let high = canvas(40, 40, 0xff10_80e0);
        let mut a = vec![0; 1600];
        let mut b = a.clone();
        assert!(render_bgrx(image(&low, 40, 40), 40, 40, 255, &mut a));
        assert!(render_bgrx(image(&high, 40, 40), 40, 40, 255, &mut b));
        assert_eq!(a, b);
        assert_eq!(a[20 * 40 + 20], 0xff10_80e0);
    }

    #[test]
    fn uniform_fit_keeps_full_selected_layout_and_bottom_content() {
        let mut source = canvas(40, 60, 0x0010_2030);
        for row in 56..60 {
            for x in 0..40 { source[(row * 40 + x) * 4..(row * 40 + x) * 4 + 4]
                .copy_from_slice(&0x00e0_8040u32.to_le_bytes()); }
        }
        let mut fitted = vec![0; 20 * 30];
        assert!(render_bgrx(image(&source, 40, 60), 20, 30, 255, &mut fitted));
        assert_eq!(fitted[28 * 20 + 10] & 0x00ff_ffff, 0x00e0_8040);
        assert_eq!(fitted[10 * 20 + 10] & 0x00ff_ffff, 0x0010_2030);
    }

    #[test]
    fn bilinear_fit_blends_interior_samples() {
        let mut source = canvas(40, 40, 0);
        for y in 0..40 { for x in 0..40 {
            let color: u32 = if (x + y) % 2 == 0 { 0x00ff_ffff } else { 0 };
            source[(y * 40 + x) * 4..(y * 40 + x) * 4 + 4].copy_from_slice(&color.to_le_bytes());
        }}
        let mut fitted = vec![0; 20 * 20];
        assert!(render_bgrx(image(&source, 40, 40), 20, 20, 255, &mut fitted));
        assert_eq!(fitted[10 * 20 + 10], 0xff80_8080);
    }

    #[test]
    fn slide_viewport_uses_full_card_source_origin() {
        let mut moving = frame();
        moving.width = 25;
        moving.draw_x = -55;
        assert_eq!(geometry(80, 100, 60, &moving), Some(Geometry {
            card_width: 80, card_height: 60, source_x: 55, source_y: 0,
        }));
        moving.draw_x = 0; // Entering from the right clips the opposite side.
        assert_eq!(geometry(80, 100, 60, &moving).unwrap().source_x, 0);
        moving.draw_x = -56;
        assert!(geometry(80, 100, 60, &moving).is_none());
        moving.draw_x = i32::MIN;
        assert!(geometry(80, 100, 60, &moving).is_none());
    }

    #[test]
    fn invalid_inputs_leave_output_unchanged() {
        let source = canvas(80, 60, 0x0010_2030);
        let mut output = vec![123; 80 * 60];
        assert!(!render_bgrx(image(&source[..source.len() - 1], 80, 60), 80, 60, 224, &mut output));
        assert!(!render_bgrx(image(&source, 80, 60), 81, 60, 224, &mut output));
        assert!(!render_bgrx(image(&source, 80, 60), 0, 60, 224, &mut output));
        assert!(output.iter().all(|pixel| *pixel == 123));
        assert!(geometry(80, 60, 61, &frame()).is_none());
    }

    #[test]
    fn zero_alpha_and_one_pixel_fit_are_defined() {
        let source = canvas(80, 60, 0x00ff_ffff);
        let mut output = vec![1; 80 * 60];
        assert!(render_bgrx(image(&source, 80, 60), 80, 60, 0, &mut output));
        assert!(output.iter().all(|pixel| *pixel == 0));
        let mut tiny = [0];
        assert!(render_bgrx(image(&source, 80, 60), 1, 1, 224, &mut tiny));
        assert_eq!(tiny[0] >> 24, 224);
    }

    #[test]
    fn bitmap_header_requires_known_bgrx_dimensions_and_orientation() {
        assert_eq!(std::mem::size_of::<BitmapHeader>(), 40);
        let header = BitmapHeader { size: 40, width: 80, height: -100,
            planes: 1, bit_count: 32, compression: 0, image_bytes: 0,
            x_pixels_per_meter: 0, y_pixels_per_meter: 0,
            colors_used: 0, colors_important: 0 };
        assert_eq!(top_down(header, 80, 100), Some(true));
        assert_eq!(top_down(BitmapHeader { height: 100, ..header }, 80, 100), Some(false));
        for invalid in [BitmapHeader { size: 39, ..header },
            BitmapHeader { bit_count: 24, ..header },
            BitmapHeader { compression: 3, ..header },
            BitmapHeader { planes: 0, ..header },
            BitmapHeader { width: 79, ..header },
            BitmapHeader { height: i32::MIN, ..header }]
        {
            assert!(top_down(invalid, 80, 100).is_none());
        }
    }

    #[test]
    fn bottom_up_canvas_crops_logical_top_rows_before_fit() {
        let mut bytes = canvas(320, 532, 0x0010_80e0);
        // A Basic card uses 284 of the 532 backing rows. Preserve its footer
        // before fitting to half size; never fit the unused backing rows.
        for row in 260..278 {
            for x in 0..320 { bytes[(row * 320 + x) * 4..(row * 320 + x) * 4 + 4]
                .copy_from_slice(&0x00e0_8040u32.to_le_bytes()); }
        }
        for row in 284..532 {
            for x in 0..320 { bytes[(row * 320 + x) * 4..(row * 320 + x) * 4 + 4]
                .copy_from_slice(&0x00ff_0000u32.to_le_bytes()); }
        }
        let reversed: Vec<u8> = bytes.chunks_exact(320 * 4).rev().flatten().copied().collect();
        let top = SourceImage { bytes: &bytes, width: 320, capacity_height: 532,
            card_height: 284, top_down: true };
        let bottom = SourceImage { bytes: &reversed, top_down: false, ..top };
        let mut a = vec![0; 160 * 142];
        let mut b = a.clone();
        assert!(render_bgrx(top, 160, 142, 255, &mut a));
        assert!(render_bgrx(bottom, 160, 142, 255, &mut b));
        assert_eq!(a, b);
        assert_eq!(a[134 * 160 + 80] & 0x00ff_ffff, 0x00e0_8040);
        assert_eq!(a[141 * 160 + 80] & 0x00ff_ffff, 0x0010_80e0);
    }
}
