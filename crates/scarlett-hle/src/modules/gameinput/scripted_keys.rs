use super::*;

/// SCARLETT_PRESS_FILE=<path>: buttons written to that file ("A", "DOWN DOWN A",
/// "LS_UP RS_RIGHT") are held one after another, then the file is emptied.
/// Buttons are held 150 ms, stick tokens (LS_*, RS_*) 1.5 s.
pub(super) fn live_press(keys: &mut Vec<KeyState>) {
    use std::sync::OnceLock;
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    static Q: Mutex<(Option<Instant>, Vec<u8>, Option<Instant>)> =
        Mutex::new((None, Vec::new(), None));
    let Some(path) = PATH.get_or_init(|| std::env::var("SCARLETT_PRESS_FILE").ok()) else {
        return;
    };
    let mut q = Q.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if q.1.is_empty() && q.0.is_none_or(|t| now - t >= Duration::from_millis(50)) {
        q.0 = Some(now);
        if let Ok(s) = std::fs::read_to_string(path) {
            if !s.trim().is_empty() {
                let _ = std::fs::write(path, "");
                q.1 = s
                    .split_whitespace()
                    .rev()
                    .filter_map(|b| match b.to_ascii_uppercase().as_str() {
                        "A" => Some(0x0D),
                        "B" => Some(0x08),
                        "UP" => Some(0x26),
                        "DOWN" => Some(0x28),
                        "LEFT" => Some(0x25),
                        "RIGHT" => Some(0x27),
                        "MENU" | "START" => Some(0x1B),
                        "VIEW" => Some(0x09),
                        "LS_UP" => Some(b'W'),
                        "LS_DOWN" => Some(b'S'),
                        "LS_LEFT" => Some(b'A'),
                        "LS_RIGHT" => Some(b'D'),
                        "RS_UP" => Some(b'I'),
                        "RS_DOWN" => Some(b'K'),
                        "RS_LEFT" => Some(b'J'),
                        "RS_RIGHT" => Some(b'L'),
                        "X" => Some(b'X'),
                        "Y" => Some(b'Y'),
                        _ => None,
                    })
                    .collect();
                q.2 = Some(now);
            }
        }
    }
    let Some(&vk) = q.1.last() else { return };
    let held = q.2.map_or(Duration::ZERO, |t| now - t);
    let hold = if b"WASDIJKL".contains(&vk) { 1500 } else { 150 };
    if held < Duration::from_millis(hold) {
        keys.push(KeyState {
            scan_code: 0,
            code_point: 0,
            virtual_key: vk,
            dead_key: false,
        });
    } else if held >= Duration::from_millis(hold + 150) {
        q.1.pop();
        q.2 = Some(now);
    }
}

/// Scripted input for unattended test runs, added to the host keys (and so
/// to the keyboard stand-in pad). Every source is off unless its switch is set.
pub(super) fn scripted_input(keys: &mut Vec<KeyState>) {
    live_press(keys);
    fast_boot_keys(keys);
}

/// SCARLETT_FAST_BOOT (testing only): independent wall-clock button
/// pulses survive fast presents, repeated polls and intervals with no
/// present. Each press has a real hold and release; optional START is
/// disjoint from A. No more synthetic input after detection or timeout.
pub(super) fn fast_boot_keys(keys: &mut Vec<KeyState>) {
    use scarlett_gpu::fastboot;
    let key = |scan: u32, vk: u8| KeyState {
        scan_code: scan,
        code_point: u32::from(vk),
        virtual_key: vk,
        dead_key: false,
    };
    let skipping=fastboot::skipping();
    if !skipping && !fastboot::active() { return; }
    let elapsed = if skipping { fastboot::world_at().map_or(Duration::ZERO,|t|t.elapsed()) }
        else { fastboot::elapsed() };
    if let Some((scan,vk))=boot_key(elapsed.as_millis() as u64,!skipping && fastboot::esc()) {
        if !keys.iter().any(|k|k.virtual_key==vk) { keys.push(key(scan,vk)); }
    }
}

/// A 1.5-second cycle: 250 ms Enter, released for at least 500 ms;
/// optionally a separate 250 ms START pulse, then a 500 ms release.
pub(super) fn boot_key(elapsed_ms:u64, esc:bool)->Option<(u32,u8)> {
    match elapsed_ms % 1500 {
        0..=249 => Some((0x1C,0x0D)),
        750..=999 if esc => Some((0x01,0x1B)),
        _ => None,
    }
}
