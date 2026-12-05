//! window host.
use super::*;

/// A visible top-level window of this process: the one the title made, if
/// it made one.
pub(super) fn title_window_class(class: &str, ex_style: u32) -> bool {
    ex_style & (WS_EX_TOOLWINDOW.0 | WS_EX_NOACTIVATE.0) == 0
        && matches!(class, "sgaWindowClass" | "ScarlettPort")
}
#[test]
pub(super) fn title_window_rejects_asi_tools() {
    assert!(title_window_class("sgaWindowClass", 0));
    assert!(title_window_class("ScarlettPort", 0));
    for name in [
        "SunwardDeveloperConsoleV1",
        "SunwardIndependentMonitor",
        "SunwardScriptHookTestOverlayV1",
        "OtherTool",
    ] {
        assert!(!title_window_class(name, 0));
    }
    assert!(!title_window_class("sgaWindowClass", WS_EX_TOOLWINDOW.0));
    assert!(!title_window_class("ScarlettPort", WS_EX_NOACTIVATE.0));
}
pub(super) fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            let mut class = [0u16; 128];
            let n = GetClassNameW(hwnd, &mut class);
            if n <= 0 {
                return true.into();
            }
            let class = String::from_utf16_lossy(&class[..n as usize]);
            let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
                && title_window_class(&class, ex_style)
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}
