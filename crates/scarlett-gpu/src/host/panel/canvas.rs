//! Compact, native-font HUD drawn into a reusable top-down DIB.
use super::{GRAPH_HEIGHT, GRAPH_WIDTH, Graph};
use std::ptr::{NonNull, null_mut};
use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::*;

pub(super) const WIDTH: u32 = 320;
pub(super) const HEIGHT: u32 = 532;

const BACK: u32 = 0x111318;
const LINE: u32 = 0x30343c;
const LABEL: u32 = 0xacb3c0;
const WHITE: u32 = 0xf0f3f7;
const GREEN: u32 = 0x66d995;
const AMBER: u32 = 0xf3bd57;
const RED: u32 = 0xff6b60;
const BLUE: u32 = 0x77b7eb;
const FONTS: [(i32, i32); 4] = [(12, 400), (14, 500), (14, 650), (36, 700)];

const fn color(rgb: u32) -> u32 {
    (rgb & 255) << 16 | rgb & 0xff00 | rgb >> 16
}

#[derive(Clone, Default)]
pub(super) struct Readings {
    pub fps: Option<f64>,
    pub ms: f64,
    pub rates: Option<[f32; 3]>,
    pub draws: u64,
    pub dispatches: u64,
    pub cpu: Option<f32>,
    pub gpu: Option<u32>,
    pub ram: Option<(u64, u64)>,
    pub vram: Option<(u64, u64)>,
    pub record: f64,
    pub submit: f64,
    pub pending: u64,
    pub gpu_name: String,
    pub loading: bool,
    pub frame_age_ms: u64,
    pub telemetry_stale: bool,
}

pub(super) struct Canvas {
    dc: HDC,
    bitmap: HBITMAP,
    bits: NonNull<u32>,
    fonts: [HFONT; 4],
    scale: i32,
}

// Canvas stays on its owning monitor UI thread.

impl Drop for Canvas {
    fn drop(&mut self) {
        // SAFETY: destroying the private DC deselects the bitmap and fonts first.
        unsafe {
            DeleteDC(self.dc);
            DeleteObject(self.bitmap);
            for font in self.fonts {
                if !font.is_null() {
                    DeleteObject(font);
                }
            }
        }
    }
}

impl Canvas {
    pub(super) fn new(scale: u32) -> Option<Self> {
        // SAFETY: all GDI objects are private and live until Drop.
        unsafe {
            let dc = CreateCompatibleDC(null_mut());
            if dc.is_null() {
                return None;
            }
            let mut info = BITMAPINFO::default();
            info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
            info.bmiHeader.biWidth = (WIDTH * scale) as i32;
            info.bmiHeader.biHeight = -((HEIGHT * scale) as i32);
            info.bmiHeader.biPlanes = 1;
            info.bmiHeader.biBitCount = 32;
            let mut bits = null_mut();
            let bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
            let Some(bits) = NonNull::new(bits.cast::<u32>()) else {
                DeleteDC(dc);
                return None;
            };
            SelectObject(dc, bitmap);
            SetBkMode(dc, TRANSPARENT as i32);
            let face: Vec<u16> = "Segoe UI".encode_utf16().chain([0]).collect();
            let fonts = FONTS.map(|(height, weight)| {
                CreateFontW(
                    -height * scale as i32,
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET.into(),
                    0,
                    0,
                    ANTIALIASED_QUALITY.into(),
                    0,
                    face.as_ptr(),
                )
            });
            Some(Self {
                dc,
                bitmap,
                bits,
                fonts,
                scale: scale as i32,
            })
        }
    }

    fn fill(&self, x: i32, y: i32, w: i32, h: i32, ink: u32) {
        let s = self.scale;
        let r = RECT {
            left: x * s,
            top: y * s,
            right: (x + w) * s,
            bottom: (y + h) * s,
        };
        // SAFETY: live DC and process-owned stock brush.
        unsafe {
            SetDCBrushColor(self.dc, color(ink));
            FillRect(self.dc, &r, GetStockObject(DC_BRUSH));
        }
    }

    fn text(&self, bounds: [i32; 4], s: &str, font: usize, ink: u32, right: bool) -> i32 {
        if s.is_empty() {
            return 0;
        }
        let [x, y, w, h] = bounds.map(|n| n * self.scale);
        let mut r = RECT {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        };
        let u: Vec<u16> = s.encode_utf16().collect();
        // SAFETY: the slice is valid for the specified length; GDI borrows the DC and font.
        unsafe {
            SelectObject(self.dc, self.fonts[font]);
            SetTextColor(self.dc, color(ink));
            let flags = DT_SINGLELINE
                | DT_VCENTER
                | DT_NOPREFIX
                | DT_END_ELLIPSIS
                | if right { DT_RIGHT } else { DT_LEFT };
            DrawTextW(self.dc, u.as_ptr(), u.len() as i32, &mut r, flags);
        }
        if font == 3 {
            let mut extent = windows_sys::Win32::Foundation::SIZE::default();
            unsafe {
                GetTextExtentPoint32W(self.dc, u.as_ptr(), u.len() as i32, &mut extent);
            }
            return extent.cx / self.scale;
        }
        0
    }

    fn row(&self, y: i32, label: &str, value: &str) {
        self.text([14, y, 140, 19], label, 1, LABEL, false);
        self.text([154, y, 152, 19], value, 2, WHITE, true);
    }

    fn plot(&self, x: i32, trace: &[u8; GRAPH_WIDTH], reference: Option<u8>, ink: u32) {
        self.fill(x, 198, GRAPH_WIDTH as i32, GRAPH_HEIGHT as i32, 0x1c2027);
        for n in 1..4 {
            self.fill(
                x,
                198 + n * GRAPH_HEIGHT as i32 / 4,
                GRAPH_WIDTH as i32,
                1,
                LINE,
            );
        }
        if let Some(y) = reference {
            for i in (0..GRAPH_WIDTH as i32).step_by(5) {
                self.fill(x + i, 198 + i32::from(y), 2, 1, 0x687180);
            }
        }
        let mut prev = None;
        for (i, &v) in trace.iter().enumerate() {
            if v == u8::MAX {
                prev = None;
                continue;
            }
            let y = i32::from(v);
            let old = prev.unwrap_or(y);
            self.fill(x + i as i32, 198 + y.min(old), 1, (y - old).abs() + 1, ink);
            prev = Some(y);
        }
    }

    fn paint_hud(
        &self,
        r: &Readings,
        graph: &Graph,
        cpu_samples: &std::collections::VecDeque<f32>,
        detail: super::presentation::DetailLevel,
    ) {
        for y in [70, 169, 256, 366, 461] {
            if y >= detail.footer_y() {
                continue;
            }
            self.fill(14, y, 292, 1, LINE);
        }
        self.text([14, 2, 292, 19], "SUNWARD / PERFORMANCE", 0, LABEL, false);
        let fps = r.fps.map_or_else(|| "—".to_owned(), |v| format!("{v:.0}"));
        let fps_ink = match r.fps {
            Some(v) if v >= 59.0 => GREEN,
            Some(v) if v >= 30.0 => AMBER,
            Some(_) => RED,
            None => LABEL,
        };
        let w = self.text([13, 22, 152, 46], &fps, 3, fps_ink, false);
        self.text([18 + w, 43, 35, 20], "FPS", 0, LABEL, false);
        let interval = if r.loading {
            format!("Loading {:.1}s", r.frame_age_ms as f64 / 1000.)
        } else if r.frame_age_ms >= 1000 {
            format!("Stall {:.1}s", r.frame_age_ms as f64 / 1000.)
        } else if r.fps.is_some() {
            format!("{:.1} ms", r.ms)
        } else {
            "Sampling…".into()
        };
        self.text([183, 28, 123, 34], &interval, 2, WHITE, true);
        for (i, label) in ["30 s high", "30 s low", "30 s average"].iter().enumerate() {
            let rate = r
                .rates
                .map_or_else(|| "—".to_owned(), |v| format!("{:.1} fps", v[i]));
            self.row(74 + 18 * i as i32, label, &rate);
        }
        self.row(
            129,
            "Draws",
            &if r.fps.is_some_and(|fps| fps > 0.) {
                format!("{} / frame", r.draws)
            } else {
                "—".into()
            },
        );
        self.row(
            148,
            "Dispatches",
            &if r.fps.is_some_and(|fps| fps > 0.) {
                format!("{} / frame", r.dispatches)
            } else {
                "—".into()
            },
        );
        self.text(
            [14, 175, 140, 19],
            &format!("FPS   0–{:.0}", graph.limits[0]),
            0,
            LABEL,
            false,
        );
        self.text(
            [166, 175, 140, 19],
            &format!("Frame ms   0–{:.0}", graph.limits[1]),
            0,
            LABEL,
            false,
        );
        for (i, x) in [14, 166].into_iter().enumerate() {
            let target = if i == 0 { 60.0 } else { super::TARGET_MS };
            let guide =
                (target <= graph.limits[i]).then(|| super::graph_y(target, graph.limits[i]));
            self.plot(
                x,
                &graph.points[i],
                guide,
                if i == 0 { GREEN } else { BLUE },
            );
        }
        if detail != super::presentation::DetailLevel::Basic {
            self.row(
                262,
                "Game CPU",
                &r.cpu.map_or_else(|| "—".into(), |v| format!("{v:.0}%")),
            );
            for i in 0..32 {
                let x = 14 + 9 * i;
                self.fill(x, 286, 7, 18, 0x272b32);
            }
            for (i, &v) in cpu_samples.iter().rev().take(32).enumerate() {
                let h = (v / 100.0 * 18.0).round().clamp(0.0, 18.0) as i32;
                self.fill(
                    14 + (31 - i as i32) * 9,
                    304 - h,
                    7,
                    h,
                    if v < 55.0 {
                        GREEN
                    } else if v < 85.0 {
                        AMBER
                    } else {
                        RED
                    },
                );
            }
            self.row(
                309,
                "GPU engine",
                &r.gpu.map_or_else(|| "—".into(), |v| format!("{v}%")),
            );
            let memory = |pair: Option<(u64, u64)>| {
                pair.map_or_else(
                    || "—".into(),
                    |(a, b)| {
                        format!(
                            "{:.1} / {:.1} GiB",
                            a as f64 / 1073741824.0,
                            b as f64 / 1073741824.0
                        )
                    },
                )
            };
            self.row(328, "System RAM", &memory(r.ram));
            self.row(347, "VRAM / budget", &memory(r.vram));
        }
        if detail == super::presentation::DetailLevel::Detailed {
            self.text([14, 370, 292, 17], "RENDER PIPELINE", 0, LABEL, false);
            self.row(389, "Recording CPU", &format!("{:.1} ms / frame", r.record));
            self.row(407, "Submission", &format!("{:.1} ms / frame", r.submit));
            self.row(425, "Pipelines", &format!("{} building", r.pending));
            self.row(443, "Frame budget", "16.67 ms");
            self.text(
                [14, 465, 292, 17],
                super::telemetry::cpu_name(),
                0,
                LABEL,
                false,
            );
            self.text([14, 483, 292, 17], &r.gpu_name, 0, LABEL, false);
        }
        self.text(
            [14, detail.footer_y(), 175, 18],
            if r.telemetry_stale {
                "Telemetry stale"
            } else {
                "Sunward PC"
            },
            0,
            if r.telemetry_stale { AMBER } else { LABEL },
            false,
        );
        self.text([196, detail.footer_y(), 110, 18], "F1  Hide", 0, WHITE, true);
    }

    // Existing callers retain the detailed layout without monitor options.
    #[allow(dead_code)]
    pub(super) fn render(
        &mut self,
        r: &Readings,
        graph: &Graph,
        cpu_samples: &std::collections::VecDeque<f32>,
    ) -> &[u32] {
        self.render_with_options(r, graph, cpu_samples, super::presentation::DetailLevel::Detailed)
    }

    pub(super) fn render_with_options(
        &mut self,
        r: &Readings,
        graph: &Graph,
        cpu_samples: &std::collections::VecDeque<f32>,
        detail: super::presentation::DetailLevel,
    ) -> &[u32] {
        // Initialize the full backing DIB, then paint only the selected card height.
        self.fill(0, 0, WIDTH as i32, HEIGHT as i32, 0);
        self.fill(0, 0, WIDTH as i32, detail.height(), BACK);
        self.paint_hud(r, graph, cpu_samples, detail);
        // SAFETY: flush this thread's GDI batch; the DIB is allocated for exactly this many pixels.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts(
                self.bits.as_ptr(),
                (WIDTH * HEIGHT) as usize * (self.scale * self.scale) as usize,
            )
        }
    }
}
