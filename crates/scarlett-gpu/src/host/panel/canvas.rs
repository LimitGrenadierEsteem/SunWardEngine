//! Compact, native-font HUD drawn into a reusable top-down DIB.
use super::{GRAPH_HEIGHT, GRAPH_WIDTH, Graph};
use std::ptr::{NonNull, null_mut};
use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::*;

pub(super) const WIDTH: u32 = 320;
pub(super) const HEIGHT: u32 = 746;

const BACK: u32 = 0x111318;
const PANEL: u32 = 0x222630;
const ACCENT: u32 = 0x77daca;
const MUTED: u32 = 0x687180;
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
    pub cpu_details: super::cpu::Reading,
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
        self.text([14, y, 144, 20], label, 1, LABEL, false);
        self.text([158, y, 148, 20], value, 2, WHITE, true);
    }

    fn section(&self, y: i32, label: &str) {
        self.fill(14, y, 292, 1, LINE);
        self.text([14, y + 3, 292, 18], label, 0, ACCENT, false);
    }

    fn plot(&self, x: i32, y: i32, trace: &[u8; GRAPH_WIDTH], reference: Option<u8>, ink: u32) {
        self.fill(x, y, GRAPH_WIDTH as i32, GRAPH_HEIGHT as i32, PANEL);
        for n in 1..4 {
            self.fill(x, y+n*GRAPH_HEIGHT as i32/4, GRAPH_WIDTH as i32, 1, LINE);
        }
        if let Some(guide) = reference {
            for i in (0..GRAPH_WIDTH as i32).step_by(5) {
                self.fill(x+i, y+i32::from(guide), 2, 1, MUTED);
            }
        }
        let mut prev = None;
        for (i, &v) in trace.iter().enumerate() {
            if v == u8::MAX { prev = None; continue; }
            let point = i32::from(v);
            let old = prev.unwrap_or(point);
            self.fill(x+i as i32, y+point.min(old), 1, (point-old).abs()+1, ink);
            prev = Some(point);
        }
    }

    fn meter(&self, y: i32, label: &str, value: &str, amount: Option<f32>, ink: u32) {
        self.row(y, label, value);
        self.fill(14, y+21, 292, 5, PANEL);
        if let Some(v) = amount.filter(|v| v.is_finite()) {
            let w = (292.0*v.clamp(0.,100.)/100.).round() as i32;
            if w > 0 { self.fill(14,y+21,w,5,ink); }
        }
    }

    fn cpu_plot(&self, x: i32, y: i32, history: &[f32], ink: u32) {
        const W: i32 = 140;
        const H: i32 = 38;
        self.fill(x,y,W,H,PANEL);
        for n in 1..4 { self.fill(x,y+n*H/4,W,1,LINE); }
        // A missing sample is a gap rather than a false zero. Fixed 30-second
        // time slots are produced by the sampler, independently of paint rate.
        for (i,&v) in history.iter().rev().take(60).enumerate() {
            if !v.is_finite() { continue; }
            let slot = 59-i as i32;
            let left = slot*W/60;
            let right = (slot+1)*W/60;
            let h = (v.clamp(0.,100.)*(H-1) as f32/100.).round() as i32;
            self.fill(x+left,y+H-h.max(1),(right-left-1).max(1),h.max(1),ink);
        }
    }

    fn paint_hud(
        &self,
        r: &Readings,
        graph: &Graph,
        detail: super::presentation::DetailLevel,
    ) {
        use super::presentation::DetailLevel;
        let dash = || "--".to_owned();
        let pct = |v: Option<f32>| v.filter(|x| x.is_finite()).map_or_else(dash, |x| format!("{x:.1}%"));
        let count = |v: Option<u32>| v.map_or_else(dash, |x| x.to_string());
        let mem = |pair: Option<(u64,u64)>| {
            pair.map_or_else(dash, |(used,total)| format!("{:.1} / {:.1} GiB",used as f64/1073741824.,total as f64/1073741824.))
        };
        let ratio = |pair: Option<(u64,u64)>| pair.and_then(|(used,total)| (total>0).then(|| (used as f64*100./total as f64) as f32));
        let mem_ink = |pair: Option<(u64,u64)>| if ratio(pair).is_some_and(|v| v>=90.) { AMBER } else { BLUE };

        // Header: clear mode and render state, not a row of acronyms.
        self.fill(14,10,3,14,ACCENT);
        self.text([23,7,183,20],"PERFORMANCE",2,WHITE,false);
        self.text([204,8,102,19],detail.name(),0,ACCENT,true);
        let stalled = !r.loading && r.frame_age_ms >= 1000;
        let (state,state_ink) = if r.loading { ("Loading",AMBER) }
            else if stalled { ("No new frames",RED) }
            else if r.telemetry_stale || r.fps.is_none() { ("Sampling",LABEL) }
            else { ("Rendering",GREEN) };
        let fps = if r.loading || (r.telemetry_stale && !stalled) { None } else { r.fps };
        let fps_text = fps.map_or_else(dash, |v| format!("{v:.1}"));
        let fps_ink = match fps {
            Some(v) if v>=59.0 => GREEN,
            Some(v) if v>=30.0 => AMBER,
            Some(_) => RED,
            None => LABEL,
        };
        let w = self.text([14,27,178,45],&fps_text,3,fps_ink,false);
        self.text([(20+w).min(168),51,35,18],"FPS",0,LABEL,false);
        self.text([190,29,116,22],state,2,state_ink,true);
        let timing = if stalled { format!("{:.1}s since frame", r.frame_age_ms as f64/1000.) }
            else if fps.is_some_and(|v| v>0.) && r.ms.is_finite() && r.ms>0. { format!("{:.1} ms/frame",r.ms) }
            else { "Frame time --".to_owned() };
        self.text([183,51,123,20],&timing,0,LABEL,true);

        // These are actual inter-present rates over a rolling 30-second window.
        self.fill(14,76,292,35,PANEL);
        for (i,(label,index)) in [("MIN",1),("AVG",2),("MAX",0)].into_iter().enumerate() {
            let x = 14+i as i32*97;
            self.text([x+7,77,82,15],label,0,LABEL,false);
            let v=r.rates.filter(|_| !r.telemetry_stale && !r.loading).map_or_else(dash,|a| format!("{:.1}",a[index]));
            self.text([x+7,92,82,18],&v,2,WHITE,false);
            if i>0 { self.fill(x,82,1,23,LINE); }
        }
        self.text([14,112,292,15],"Stats: 30 s | Graphs: recent frames",0,LABEL,false);
        self.text([14,127,140,17],&format!("FPS / 0-{:.0}",graph.limits[0]),0,LABEL,false);
        self.text([166,127,140,17],&format!("Frame time / 0-{:.0} ms",graph.limits[1]),0,LABEL,false);
        for (i,x) in [14,166].into_iter().enumerate() {
            let target = if i==0 {60.0} else {super::TARGET_MS};
            let guide = (target<=graph.limits[i]).then(|| super::graph_y(target,graph.limits[i]));
            self.plot(x,144,&graph.points[i],guide,if i==0 {GREEN} else {BLUE});
        }

        if detail != DetailLevel::Basic {
            self.section(200,"HARDWARE LOAD");
            let c=&r.cpu_details;
            self.meter(223,"Game CPU",&pct(r.cpu),r.cpu,ACCENT);
            self.meter(254,"System CPU",&pct(c.system),c.system,BLUE);
            self.meter(285,"Game GPU engine",&pct(r.gpu.map(|v|v as f32)),r.gpu.map(|v|v as f32),ACCENT);
            self.meter(316,"System RAM",&mem(r.ram),ratio(r.ram),mem_ink(r.ram));
            self.meter(347,"VRAM / budget",&mem(r.vram),ratio(r.vram),mem_ink(r.vram));
            self.text([14,377,292,15],"CPU history / 30 s / 0-100%",0,LABEL,false);
            self.text([14,392,140,17],&format!("Game max {}",pct(c.game_peak)),0,ACCENT,false);
            self.text([166,392,140,17],&format!("System max {}",pct(c.system_peak)),0,BLUE,false);
            self.cpu_plot(14,409,&c.game_history,ACCENT);
            self.cpu_plot(166,409,&c.system_history,BLUE);
        }
        if detail == DetailLevel::Detailed {
            let c=&r.cpu_details;
            self.section(456,"CPU DETAILS");
            self.text([14,478,292,18],super::telemetry::cpu_name(),0,LABEL,false);
            self.row(497,"Cores / logical CPUs",&format!("{} / {}",count(c.physical),count(c.logical)));
            self.row(517,"Game threads",&count(c.threads));
            self.row(537,"Busiest system CPU",&c.busiest.as_ref().map_or_else(dash,|(id,v)| format!("{}: {:.1}%",id,v)));
            let n=c.per_cpu.len();
            let columns=n.min(32);
            let caption=if n==0 {"Logical CPU load unavailable".to_owned()} else if n>32 {format!("{n} logical CPUs / grouped peak bars")} else {format!("{n} logical CPUs / system load")};
            self.text([14,560,292,17],&caption,0,LABEL,false);
            for i in 0..columns {
                let start=i*n/columns;
                let end=(i+1)*n/columns;
                let v=c.per_cpu[start..end].iter().map(|(_,v)|*v).filter(|v|v.is_finite()).reduce(f32::max);
                let x=14+(i*292/columns) as i32;
                let w=(((i+1)*292/columns) as i32-(x-14)-2).max(1);
                self.fill(x,579,w,28,PANEL);
                if let Some(v)=v {
                    let h=(v.clamp(0.,100.)*28./100.).round() as i32;
                    if h>0 { self.fill(x,607-h,w,h,if v>=90. {AMBER} else {BLUE}); }
                }
            }
            self.section(616,"RENDER DETAILS");
            self.text([14,638,292,18],&r.gpu_name,0,LABEL,false);
            let active = fps.is_some_and(|v|v>0.) && !stalled;
            self.row(657,"Draws / dispatches",&if active {format!("{} / {}",r.draws,r.dispatches)} else {dash()});
            self.row(677,"Record / submit (ms)",&if active {format!("{:.1} / {:.1}",r.record,r.submit)} else {dash()});
            self.row(697,"Pipelines building",&if r.telemetry_stale {dash()} else {r.pending.to_string()});
        }

        let footer=detail.footer_y();
        self.fill(14,footer-5,292,1,LINE);
        self.text([14,footer,100,18],"F1  Hide",0,WHITE,false);
        self.text([114,footer,192,18],"Shift+F1  Change view",0,LABEL,true);
    }

    // Existing callers retain the detailed layout without monitor options.
    #[allow(dead_code)]
    pub(super) fn render(
        &mut self,
        r: &Readings,
        graph: &Graph,
    ) -> &[u32] {
        self.render_with_options(r, graph, super::presentation::DetailLevel::Detailed)
    }

    pub(super) fn render_with_options(
        &mut self,
        r: &Readings,
        graph: &Graph,
        detail: super::presentation::DetailLevel,
    ) -> &[u32] {
        // Initialize the full backing DIB, then paint only the selected card height.
        self.fill(0, 0, WIDTH as i32, HEIGHT as i32, 0);
        self.fill(0, 0, WIDTH as i32, detail.height(), BACK);
        self.paint_hud(r, graph, detail);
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
