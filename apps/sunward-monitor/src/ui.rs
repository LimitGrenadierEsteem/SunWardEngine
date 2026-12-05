use std::{
    io,
    ptr::{null, null_mut},
    time::{Duration, Instant},
};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F1};
use windows_sys::Win32::UI::WindowsAndMessaging::*;
const W: i32 = 360;
const H: i32 = 390;
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
extern "system" fn wndproc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    unsafe {
        match m {
            WM_NCHITTEST => HTTRANSPARENT as LRESULT,
            WM_MOUSEACTIVATE => MA_NOACTIVATE as LRESULT,
            WM_ERASEBKGND => 1,
            WM_PAINT => {
                let mut p = PAINTSTRUCT::default();
                BeginPaint(h, &mut p);
                EndPaint(h, &p);
                0
            }
            WM_CLOSE => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(h, m, w, l),
        }
    }
}
pub struct Ui {
    hwnd: HWND,
    dc: HDC,
    bitmap: HBITMAP,
    previous: HGDIOBJ,
    shown: bool,
    prev_key: bool,
    next_paint: Instant,
    paints: u64,
}
impl Drop for Ui {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.previous);
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
            DestroyWindow(self.hwnd);
        }
    }
}
impl Ui {
    pub fn new(shown: bool) -> io::Result<Self> {
        let class = wide("SunwardExternalMonitorV1");
        let title = wide("Sunward Monitor");
        unsafe {
            let instance = GetModuleHandleW(null());
            let wc = WNDCLASSW {
                lpfnWndProc: Some(wndproc),
                hInstance: instance,
                lpszClassName: class.as_ptr(),
                ..Default::default()
            };
            if RegisterClassW(&wc) == 0 {
                return Err(io::Error::last_os_error());
            }
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TRANSPARENT,
                class.as_ptr(),
                title.as_ptr(),
                WS_POPUP,
                0,
                0,
                W,
                H,
                null_mut(),
                null_mut(),
                instance,
                null(),
            );
            if hwnd.is_null() {
                return Err(io::Error::last_os_error());
            }
            let screen = GetDC(hwnd);
            let dc = CreateCompatibleDC(screen);
            let bitmap = CreateCompatibleBitmap(screen, W, H);
            ReleaseDC(hwnd, screen);
            if dc.is_null() || bitmap.is_null() {
                if !dc.is_null() {
                    DeleteDC(dc);
                }
                if !bitmap.is_null() {
                    DeleteObject(bitmap);
                }
                DestroyWindow(hwnd);
                return Err(io::Error::last_os_error());
            }
            let previous = SelectObject(dc, bitmap);
            Ok(Self {
                hwnd,
                dc,
                bitmap,
                previous,
                shown,
                prev_key: false,
                next_paint: Instant::now(),
                paints: 0,
            })
        }
    }
    pub fn paints(&self) -> u64 {
        self.paints
    }
    pub fn update(&mut self, pid: u32, game: usize, exited: bool, lines: &[String]) -> bool {
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    return false;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let game = game as HWND;
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: GetSystemMetrics(SM_CXSCREEN),
                bottom: GetSystemMetrics(SM_CYSCREEN),
            };
            let mut owner = 0;
            let foreground = GetForegroundWindow();
            GetWindowThreadProcessId(foreground, &mut owner);
            let down = GetAsyncKeyState(VK_F1 as i32) < 0;
            if down && !self.prev_key && owner == pid {
                self.shown = !self.shown;
            }
            self.prev_key = down;
            if Instant::now() < self.next_paint {
                return true;
            }
            self.next_paint = Instant::now() + Duration::from_millis(100);
            let mut game_pid = 0;
            if !game.is_null() {
                GetWindowThreadProcessId(game, &mut game_pid);
            }
            let visible = game.is_null()
                || (game_pid == pid
                    && IsIconic(game) == 0
                    && owner == pid
                    && GetWindowRect(game, &mut rect) != 0);
            if !exited && (!self.shown || !visible) {
                ShowWindow(self.hwnd, SW_HIDE);
                return true;
            }
            let x = (rect.right - W - 8).max(rect.left);
            let y = rect.top + 8;
            let mut old = RECT::default();
            if GetWindowRect(self.hwnd, &mut old) == 0
                || old.left != x
                || old.top != y
                || IsWindowVisible(self.hwnd) == 0
            {
                SetWindowPos(
                    self.hwnd,
                    HWND_TOPMOST,
                    x,
                    y,
                    W,
                    H,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
            let brush = CreateSolidBrush(0x00181311);
            let bounds = RECT {
                left: 0,
                top: 0,
                right: W,
                bottom: H,
            };
            FillRect(self.dc, &bounds, brush);
            DeleteObject(brush);
            let font = GetStockObject(DEFAULT_GUI_FONT);
            let old_font = SelectObject(self.dc, font);
            SetBkMode(self.dc, TRANSPARENT as i32);
            for (i, line) in lines.iter().enumerate() {
                SetTextColor(self.dc, if i == 0 { 0x0095d966 } else { 0x00f7f3f0 });
                let u = wide(line);
                let mut r = RECT {
                    left: 12,
                    top: 8 + i as i32 * 21,
                    right: W - 8,
                    bottom: 29 + i as i32 * 21,
                };
                DrawTextW(
                    self.dc,
                    u.as_ptr(),
                    (u.len() - 1) as i32,
                    &mut r,
                    DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS,
                );
            }
            SelectObject(self.dc, old_font);
            let dc = GetDC(self.hwnd);
            if !dc.is_null() {
                if BitBlt(dc, 0, 0, W, H, self.dc, 0, 0, SRCCOPY) != 0 {
                    self.paints += 1;
                }
                ReleaseDC(self.hwnd, dc);
            }
        }
        true
    }
}
