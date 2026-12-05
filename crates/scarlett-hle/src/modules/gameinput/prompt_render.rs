//! Native PC prompt artwork inside a verified Main_Button_N.
//!
//! Build a complete unattached Sprite, then attach it as the last child of the
//! exact platform artwork node. Its opaque background covers the original
//! bounds. Parent transforms, hold rings, and prompt spacing remain native.
//!
//! AS3 builtins retained in this executable: beginFill677ff36/endFill677ffaf/
//! drawRect677ad48/getChildAt677affc/numChildren677f731/
//! addChild6784547/mouseChildren677f74c. Public reference:
//! airsdk.dev/reference/actionscript/3.0/flash/display/
//! Dynamic traits name access is read-only and guarded by d42740/d42660.

use super::bindings::{
    self, Activation, Axis, Binding, Direction, Glyph, KeyCluster, Keycap, MouseButton,
    PromptContext,
};
use super::native::{Arg, Native, Object, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};

static STAGES: AtomicU32 = AtomicU32::new(0);
fn stage(index: u32, name: &'static str) {
    let flag = 1u32 << index;
    if STAGES.fetch_or(flag, Ordering::Relaxed) & flag == 0 {
        tracing::info!(stage = name, "PC prompt renderer stage");
    }
}

const TAG_PREFIX: &str = "__scarlett_pc_glyph_v2_";
const MAX_NODES: usize = 64;
const MAX_DEPTH: usize = 5;
const DARK: u32 = 0x15191d;
const LIGHT: u32 = 0xf3f5f7;

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}
impl Rect {
    fn valid(self) -> bool {
        [self.x, self.y, self.width, self.height]
            .iter()
            .all(|v| v.is_finite())
            && self.x.abs() <= 16384.0
            && self.y.abs() <= 16384.0
            && (1.0..=1024.0).contains(&self.width)
            && (1.0..=1024.0).contains(&self.height)
            && (0.125..=8.0).contains(&(self.width / self.height))
    }
}
#[derive(Clone, Debug)]
enum Shape {
    Rectangle(Rect),
    Polygon(Vec<(f64, f64)>),
}
#[derive(Clone, Debug)]
struct Paint {
    color: u32,
    shape: Shape,
}
#[derive(Clone, Debug)]
struct Plan {
    paint: Vec<Paint>,
}
impl Plan {
    fn new() -> Self {
        Self { paint: Vec::new() }
    }
    fn rect(&mut self, color: u32, x: f64, y: f64, width: f64, height: f64) {
        if width > 0.0 && height > 0.0 {
            self.paint.push(Paint {
                color,
                shape: Shape::Rectangle(Rect {
                    x,
                    y,
                    width,
                    height,
                }),
            });
        }
    }
    fn polygon(&mut self, color: u32, points: &[(f64, f64)]) {
        if points.len() >= 3 {
            self.paint.push(Paint {
                color,
                shape: Shape::Polygon(points.to_vec()),
            });
        }
    }
    fn transformed(&mut self, other: Plan, x: f64, y: f64, width: f64, height: f64) {
        for paint in other.paint {
            let shape = match paint.shape {
                Shape::Rectangle(r) => Shape::Rectangle(Rect {
                    x: x + r.x * width / 100.0,
                    y: y + r.y * height / 100.0,
                    width: r.width * width / 100.0,
                    height: r.height * height / 100.0,
                }),
                Shape::Polygon(points) => Shape::Polygon(
                    points
                        .into_iter()
                        .map(|(px, py)| (x + px * width / 100.0, y + py * height / 100.0))
                        .collect(),
                ),
            };
            self.paint.push(Paint {
                color: paint.color,
                shape,
            });
        }
    }
}
fn plan(id: u32, context: PromptContext, mouse_enabled: bool) -> Option<Plan> {
    let descriptor = bindings::lookup(id, context)?;
    let invariant = || {
        let menu = bindings::lookup(id, PromptContext::Menu)?.preferred_binding()?;
        let game = bindings::lookup(id, PromptContext::Gameplay)?.preferred_binding()?;
        (menu == game).then_some(menu)
    };
    let preferred = descriptor.preferred_binding().or_else(invariant);
    let mut selected: Vec<Binding> = match preferred {
        Some(binding) if binding.activation == Activation::Always || mouse_enabled => vec![binding],
        _ => descriptor
            .choices
            .iter()
            .copied()
            .filter(|binding| binding.activation == Activation::Always || mouse_enabled)
            .collect(),
    };
    selected.dedup();
    if selected.is_empty() || selected.len() > 4 {
        return None;
    }
    let mut result = Plan::new();
    result.rect(DARK, 0.0, 0.0, 100.0, 100.0);
    if selected.len() == 2
        && selected
            .iter()
            .all(|binding| matches!(binding.glyph, Glyph::Keycap(_)))
    {
        // Two compact symbols share one readable keycap frame. Long words and
        // two tiny separate border rectangles would be illegible at 24 pixels.
        result.rect(LIGHT, 3.0, 12.0, 94.0, 76.0);
        result.rect(DARK, 9.0, 18.0, 82.0, 61.0);
        for (binding, x) in selected.into_iter().zip([14.0, 58.0]) {
            let mut glyph = draw_glyph(binding.glyph);
            glyph.paint.drain(..2);
            for paint in &mut glyph.paint {
                match &mut paint.shape {
                    Shape::Rectangle(r) => {
                        r.x = (r.x - 20.0) * 100.0 / 60.0;
                        r.y = (r.y - 20.0) * 100.0 / 60.0;
                        r.width *= 100.0 / 60.0;
                        r.height *= 100.0 / 60.0;
                    }
                    Shape::Polygon(points) => {
                        for (x, y) in points {
                            *x = (*x - 20.0) * 100.0 / 60.0;
                            *y = (*y - 20.0) * 100.0 / 60.0;
                        }
                    }
                }
            }
            result.transformed(glyph, x, 28.0, 28.0, 44.0);
        }
        result.polygon(
            LIGHT,
            &[(46.0, 65.0), (50.0, 65.0), (55.0, 32.0), (51.0, 32.0)],
        );
        return Some(result);
    }
    let tiles: &[(f64, f64, f64, f64)] = match selected.len() {
        1 => &[(2.0, 2.0, 96.0, 96.0)],
        2 => &[(0.0, 21.0, 44.0, 58.0), (56.0, 21.0, 44.0, 58.0)],
        3 => &[
            (0.0, 0.0, 47.0, 47.0),
            (53.0, 0.0, 47.0, 47.0),
            (26.5, 53.0, 47.0, 47.0),
        ],
        _ => &[
            (0.0, 0.0, 47.0, 47.0),
            (53.0, 0.0, 47.0, 47.0),
            (0.0, 53.0, 47.0, 47.0),
            (53.0, 53.0, 47.0, 47.0),
        ],
    };
    if selected.len() == 2 {
        result.polygon(
            LIGHT,
            &[(46.0, 64.0), (50.0, 64.0), (55.0, 36.0), (51.0, 36.0)],
        );
    }
    for (binding, &(x, y, w, h)) in selected.into_iter().zip(tiles) {
        let tile = draw_glyph(binding.glyph);
        result.transformed(tile, x, y, w, h);
    }
    (result.paint.len() <= 512).then_some(result)
}
fn draw_glyph(glyph: Glyph) -> Plan {
    let mut p = Plan::new();
    match glyph {
        Glyph::Keycap(key) => draw_key(&mut p, key),
        Glyph::KeyCluster(keys) => draw_cluster(&mut p, keys),
        Glyph::MouseButton(button) => draw_mouse(&mut p, Some(button), None),
        Glyph::MouseMovement(axis) => draw_mouse(&mut p, None, Some(axis)),
    }
    p
}
fn draw_key(p: &mut Plan, key: Keycap) {
    if key == Keycap::Space {
        // A wide spacebar stays distinct from the letter-key frames.
        p.rect(LIGHT, 3.0, 28.0, 94.0, 44.0);
        p.rect(DARK, 9.0, 34.0, 82.0, 32.0);
    } else {
        p.rect(LIGHT, 3.0, 12.0, 94.0, 76.0);
        p.rect(DARK, 9.0, 18.0, 82.0, 61.0);
    }
    match key {
        Keycap::Character(c) => draw_text(p, &c.to_string(), 21.0, 24.0, 58.0, 49.0, LIGHT),
        Keycap::Escape => draw_text(p, "ESC", 16.0, 33.0, 68.0, 31.0, LIGHT),
        Keycap::Control => draw_text(p, "CTL", 16.0, 33.0, 68.0, 31.0, LIGHT),
        Keycap::CapsLock => {
            arrow(p, Direction::Up, 28.0, 23.0, 44.0, 38.0);
            p.rect(LIGHT, 39.0, 66.0, 22.0, 5.0);
        }
        Keycap::Shift => arrow(p, Direction::Up, 25.0, 24.0, 50.0, 46.0),
        Keycap::Arrow(direction) => arrow(p, direction, 24.0, 24.0, 52.0, 47.0),
        Keycap::Enter => {
            p.rect(LIGHT, 65.0, 28.0, 7.0, 27.0);
            p.rect(LIGHT, 37.0, 49.0, 35.0, 7.0);
            p.polygon(LIGHT, &[(24.0, 52.5), (43.0, 37.0), (43.0, 68.0)]);
        }
        Keycap::Backspace => {
            p.polygon(
                LIGHT,
                &[
                    (21.0, 48.0),
                    (37.0, 30.0),
                    (77.0, 30.0),
                    (77.0, 66.0),
                    (37.0, 66.0),
                ],
            );
            p.polygon(
                DARK,
                &[
                    (28.0, 48.0),
                    (40.0, 36.0),
                    (71.0, 36.0),
                    (71.0, 60.0),
                    (40.0, 60.0),
                ],
            );
            p.polygon(
                LIGHT,
                &[(46.0, 39.0), (51.0, 39.0), (64.0, 57.0), (59.0, 57.0)],
            );
            p.polygon(
                LIGHT,
                &[(59.0, 39.0), (64.0, 39.0), (51.0, 57.0), (46.0, 57.0)],
            );
        }
        Keycap::Space => p.rect(LIGHT, 24.0, 47.0, 52.0, 6.0),
        Keycap::Tab => {
            arrow(p, Direction::Right, 24.0, 30.0, 47.0, 36.0);
            p.rect(LIGHT, 75.0, 30.0, 6.0, 36.0);
        }
    }
}
fn draw_cluster(p: &mut Plan, keys: KeyCluster) {
    for (key, x, y) in [
        (keys.up, 33.5, 0.0),
        (keys.left, 0.0, 51.0),
        (keys.down, 33.5, 51.0),
        (keys.right, 67.0, 51.0),
    ] {
        if let Some(key) = key {
            p.transformed(draw_glyph(Glyph::Keycap(key)), x, y, 33.0, 49.0);
        }
    }
}
fn arrow(p: &mut Plan, direction: Direction, x: f64, y: f64, w: f64, h: f64) {
    let template = [
        (50.0, 0.0),
        (100.0, 45.0),
        (68.0, 45.0),
        (68.0, 100.0),
        (32.0, 100.0),
        (32.0, 45.0),
        (0.0, 45.0),
    ];
    let points: Vec<_> = template
        .into_iter()
        .map(|(a, b)| {
            let (a, b) = match direction {
                Direction::Up => (a, b),
                Direction::Right => (100.0 - b, a),
                Direction::Down => (100.0 - a, 100.0 - b),
                Direction::Left => (b, 100.0 - a),
            };
            (x + a * w / 100.0, y + b * h / 100.0)
        })
        .collect();
    p.polygon(LIGHT, &points);
}
fn draw_mouse(p: &mut Plan, button: Option<MouseButton>, movement: Option<Axis>) {
    p.polygon(
        LIGHT,
        &[
            (36.0, 5.0),
            (64.0, 5.0),
            (78.0, 18.0),
            (78.0, 73.0),
            (67.0, 92.0),
            (33.0, 92.0),
            (22.0, 73.0),
            (22.0, 18.0),
        ],
    );
    p.polygon(
        DARK,
        &[
            (38.0, 11.0),
            (62.0, 11.0),
            (72.0, 21.0),
            (72.0, 71.0),
            (63.0, 86.0),
            (37.0, 86.0),
            (28.0, 71.0),
            (28.0, 21.0),
        ],
    );
    p.rect(LIGHT, 47.0, 10.0, 6.0, 37.0);
    p.rect(LIGHT, 26.0, 43.0, 48.0, 5.0);
    p.rect(LIGHT, 43.0, 21.0, 14.0, 18.0);
    match button {
        Some(MouseButton::Left) => p.polygon(
            LIGHT,
            &[
                (38.0, 14.0),
                (44.0, 14.0),
                (44.0, 40.0),
                (31.0, 40.0),
                (31.0, 22.0),
            ],
        ),
        Some(MouseButton::Right) => p.polygon(
            LIGHT,
            &[
                (56.0, 14.0),
                (62.0, 14.0),
                (69.0, 22.0),
                (69.0, 40.0),
                (56.0, 40.0),
            ],
        ),
        Some(MouseButton::Middle) => {
            p.rect(DARK, 40.0, 18.0, 20.0, 24.0);
            p.rect(LIGHT, 43.0, 21.0, 14.0, 18.0);
        }
        None => {}
    }
    if let Some(axis) = movement {
        if matches!(axis, Axis::Horizontal | Axis::Both) {
            arrow(p, Direction::Left, 0.0, 48.0, 18.0, 20.0);
            arrow(p, Direction::Right, 82.0, 48.0, 18.0, 20.0);
        }
        if matches!(axis, Axis::Vertical | Axis::Both) {
            arrow(p, Direction::Up, 39.0, 49.0, 22.0, 16.0);
            arrow(p, Direction::Down, 39.0, 68.0, 22.0, 16.0);
        }
    }
}
fn draw_text(p: &mut Plan, text: &str, x: f64, y: f64, width: f64, height: f64, color: u32) {
    let count = text.chars().count();
    if count == 0 {
        return;
    }
    let unit = (width / (count as f64 * 6.0 - 1.0)).min(height / 7.0);
    let offset_x = x + (width - (count as f64 * 6.0 - 1.0) * unit) / 2.0;
    let offset_y = y + (height - 7.0 * unit) / 2.0;
    for (index, ch) in text.chars().enumerate() {
        for (row, bits) in font(ch).into_iter().enumerate() {
            let mut start = None;
            for column in 0..=5 {
                let active = column < 5 && (bits & (1 << (4 - column))) != 0;
                if active && start.is_none() {
                    start = Some(column);
                }
                if !active {
                    if let Some(first) = start.take() {
                        p.rect(
                            color,
                            offset_x + (index as f64 * 6.0 + first as f64) * unit,
                            offset_y + row as f64 * unit,
                            (column - first) as f64 * unit,
                            unit,
                        );
                    }
                }
            }
        }
    }
}
fn font(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [31, 4, 4, 4, 4, 4, 31],
        'J' => [7, 2, 2, 2, 18, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        _ => [0; 7],
    }
}
fn dynamic_class(base: usize, object: Object) -> Option<(String, String)> {
    let traits = super::read_copy::<usize>(object.address.checked_add(0x28)?)?;
    if super::read_copy::<u8>(traits.checked_add(0x88)?)? & 0x20 != 0 {
        return None;
    }
    let vtable = super::read_copy::<usize>(traits)?;
    if super::read_copy::<usize>(vtable.checked_add(0x20)?)? != base + 0x00d4_2740
        || super::read_copy::<usize>(vtable.checked_add(0x30)?)? != base + 0x00d4_2660
    {
        return None;
    }
    let local = super::read_copy::<usize>(traits.checked_add(0xd8)?)?;
    let namespace = super::read_copy::<usize>(traits.checked_add(0xd0)?)?;
    let namespace = super::read_copy::<usize>(namespace.checked_add(0x38)?)?;
    Some((node_string(namespace, 64)?, node_string(local, 64)?))
}
fn dynamic_icon_id(base: usize, object: Object) -> Option<u32> {
    let (namespace, name) = dynamic_class(base, object)?;
    if namespace != "platform_xbsx.input_icons" {
        return None;
    }
    let id = name.strip_prefix("Main_Button_")?;
    if id.is_empty() || id.len() > 3 || !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    id.parse().ok()
}
pub(super) fn prompt_container(base: usize, address: usize) -> Option<Object> {
    let object = Object::from_borrowed_display(address)?;
    let (namespace, name) = dynamic_class(base, object)?;
    (namespace == "rockstar.input_icons"
        && matches!(
            name.as_str(),
            "InputIconV2" | "InputIconHint" | "InputIconTarget"
        ))
    .then_some(object)
}

fn node_string(node: usize, maximum: usize) -> Option<String> {
    let data = super::read_copy::<usize>(node)?;
    let length = super::read_copy::<u32>(node.checked_add(0x20)?)? as usize;
    if length == 0 || length > maximum {
        return None;
    }
    String::from_utf8(super::read_bytes(data, length)?).ok()
}
fn get_bounds(native: Native, object: Object) -> Option<Rect> {
    let [x1, y1, x2, y2] = native.display_bounds(object)?;
    // The original getBounds converts the native twip rectangle by0.05.
    let rect = Rect {
        x: f64::from(x1) / 20.0,
        y: f64::from(y1) / 20.0,
        width: f64::from(x2 - x1) / 20.0,
        height: f64::from(y2 - y1) / 20.0,
    };
    rect.valid().then_some(rect)
}
/// Synchronous post-generator callback only. The native returned handle owns
/// the initial object; native Values retain each traversed child for this call.
pub(super) fn repaint(
    base: usize,
    native: Native,
    object: Object,
    context: PromptContext,
    mouse_enabled: bool,
) -> usize {
    let mut pending: Vec<(Option<Value>, Object, usize)> = vec![(None, object, 0)];
    let mut seen = HashSet::new();
    let mut painted = 0;
    while let Some((_owner, current, depth)) = pending.pop() {
        if seen.len() >= MAX_NODES || !seen.insert(current.address) {
            continue;
        }
        if let Some(id) = dynamic_icon_id(base, current) {
            if let Some(plan) = plan(id, context, mouse_enabled) {
                let name = format!("{TAG_PREFIX}{id}_{context:?}_m{}", u8::from(mouse_enabled));
                if apply(native, current, &plan, &name) {
                    painted += 1;
                }
            }
            continue;
        }
        if depth >= MAX_DEPTH {
            continue;
        }
        let Some(count) = native.number(current, c"numChildren") else {
            continue;
        };
        if count.fract() != 0.0 || !(0.0..=32.0).contains(&count) {
            continue;
        }
        for index in 0..count as usize {
            let Some(value) = native.invoke(current, c"getChildAt", &[Arg::Number(index as f64)])
            else {
                continue;
            };
            if let Some(child) = value.object() {
                pending.push((Some(value), child, depth + 1));
            }
        }
    }
    painted
}
fn apply(native: Native, original: Object, plan: &Plan, name: &str) -> bool {
    let Ok(name) = std::ffi::CString::new(name) else {
        return false;
    };
    let mut previous = Vec::new();
    let Some(children) = native.number(original, c"numChildren") else {
        return false;
    };
    if children.fract() != 0.0 || !(0.0..=32.0).contains(&children) {
        return false;
    }
    for index in 0..children as usize {
        let Some(value) = native.invoke(original, c"getChildAt", &[Arg::Number(index as f64)])
        else {
            return false;
        };
        let Some(child) = value.object() else {
            continue;
        };
        let Some(label) = native.get(child, c"name").and_then(|value| value.text(96)) else {
            continue;
        };
        if label.as_bytes() == name.as_bytes() {
            return false;
        }
        if label.starts_with(TAG_PREFIX) {
            previous.push(value);
        }
    }
    stage(0, "local bounds enter");
    let Some(bounds) = get_bounds(native, original) else {
        stage(1, "local bounds rejected");
        return false;
    };
    stage(2, "local bounds ready; create sprite");
    let Some(sprite) = native.create(c"flash.display.Sprite", &[]) else {
        stage(3, "sprite creation rejected");
        return false;
    };
    stage(4, "sprite created; set properties");
    let Some(object) = sprite.object() else {
        return false;
    };
    if !native.set(object, c"name", Arg::Text(&name))
        || !native.set(object, c"mouseEnabled", Arg::Bool(false))
        || !native.set(object, c"mouseChildren", Arg::Bool(false))
        || !native.set(object, c"x", Arg::Number(bounds.x))
        || !native.set(object, c"y", Arg::Number(bounds.y))
    {
        return false;
    }
    stage(5, "properties ready; resolve graphics");
    let Some(graphics_value) = native.graphics(object) else {
        stage(6, "graphics dependency rejected");
        return false;
    };
    stage(7, "graphics ready; draw artwork");
    let Some(graphics) = graphics_value.object() else {
        return false;
    };
    let mut current_color = None;
    for paint in &plan.paint {
        if current_color != Some(paint.color) {
            if current_color.is_some() && native.invoke(graphics, c"endFill", &[]).is_none() {
                return false;
            }
            if native
                .invoke(
                    graphics,
                    c"beginFill",
                    &[Arg::Number(paint.color as f64), Arg::Number(1.0)],
                )
                .is_none()
            {
                return false;
            }
            current_color = Some(paint.color);
        }
        let good = match &paint.shape {
            Shape::Rectangle(r) => native
                .invoke(
                    graphics,
                    c"drawRect",
                    &[
                        Arg::Number(r.x * bounds.width / 100.0),
                        Arg::Number(r.y * bounds.height / 100.0),
                        Arg::Number(r.width * bounds.width / 100.0),
                        Arg::Number(r.height * bounds.height / 100.0),
                    ],
                )
                .is_some(),
            Shape::Polygon(points) => {
                let (first, rest) = points.split_first().unwrap();
                let mut ok = native
                    .invoke(
                        graphics,
                        c"moveTo",
                        &[
                            Arg::Number(first.0 * bounds.width / 100.0),
                            Arg::Number(first.1 * bounds.height / 100.0),
                        ],
                    )
                    .is_some();
                for (x, y) in rest.iter().chain(std::iter::once(first)) {
                    ok = ok
                        && native
                            .invoke(
                                graphics,
                                c"lineTo",
                                &[
                                    Arg::Number(x * bounds.width / 100.0),
                                    Arg::Number(y * bounds.height / 100.0),
                                ],
                            )
                            .is_some();
                }
                ok
            }
        };
        if !good {
            return false;
        }
    }
    if current_color.is_some() && native.invoke(graphics, c"endFill", &[]).is_none() {
        return false;
    }
    // First mutation of the title display tree: every earlier operation only
    // touched the unattached temporary Sprite.
    stage(8, "artwork ready; attach");
    let attached = native
        .invoke(original, c"addChild", &[sprite.argument()])
        .and_then(|value| value.object())
        .is_some_and(|child| child.address == object.address);
    if !attached {
        stage(9, "attachment rejected");
        return false;
    }
    stage(10, "artwork attached");
    // The replacement is now complete and topmost. Retain old Values while
    // removing their display children; all references drop within this VM call.
    for value in previous {
        let _ = native.invoke(original, c"removeChild", &[value.argument()]);
    }
    true
}
pub(super) fn validate(base: usize, size: usize) -> bool {
    [
        (
            0x00d4_2740,
            &[
                0x48, 0x8b, 0x89, 0xd8, 0, 0, 0, 0x48, 0x89, 0xd0, 0x48, 0x89, 0x0a, 0xff, 0x41,
                0x18, 0xc3,
            ][..],
        ),
        (
            0x00d4_2660,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
                0x40, 0x48, 0x8b, 0x01, 0x4c, 0x8b, 0xb1, 0xd0, 0, 0, 0,
            ][..],
        ),
    ]
    .iter()
    .all(|(rva, bytes)| {
        super::inside(size, *rva, bytes.len())
            && super::read_bytes(base.saturating_add(*rva), bytes.len()).as_deref() == Some(*bytes)
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_supported_prompt_fits_original_bounds() {
        for id in [
            4, 7, 5, 6, 9, 10, 11, 30, 31, 32, 33, 34, 35, 16, 36, 37, 25, 39, 38, 17, 19, 18, 26,
            28, 27,
        ] {
            for context in [
                PromptContext::Unknown,
                PromptContext::Menu,
                PromptContext::Gameplay,
            ] {
                let plan = plan(id, context, true).unwrap();
                assert!(plan.paint.len() <= 512);
                for paint in plan.paint {
                    let points = match paint.shape {
                        Shape::Rectangle(r) => vec![(r.x, r.y), (r.x + r.width, r.y + r.height)],
                        Shape::Polygon(points) => points,
                    };
                    for (x, y) in points {
                        assert!(x.is_finite() && y.is_finite());
                        assert!((-0.00001..=100.00001).contains(&x), "{id}: x={x}");
                        assert!((-0.00001..=100.00001).contains(&y), "{id}: y={y}");
                    }
                }
            }
        }
    }
    #[test]
    fn disabled_mouse_mode_does_not_advertise_mouse_only_controls() {
        assert!(plan(35, PromptContext::Menu, false).is_none());
        assert!(plan(37, PromptContext::Gameplay, false).is_none());
        assert!(plan(26, PromptContext::Unknown, false).is_some());
        assert!(plan(28, PromptContext::Gameplay, false).is_some());
    }

    #[test]
    fn invalid_geometry_and_unverified_ids_are_declined() {
        for rect in [
            Rect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 10.0,
            },
            Rect {
                x: f64::NAN,
                y: 0.0,
                width: 20.0,
                height: 20.0,
            },
            Rect {
                x: 0.0,
                y: 0.0,
                width: 500.0,
                height: 1.0,
            },
        ] {
            assert!(!rect.valid());
        }
        assert!(plan(58, PromptContext::Menu, true).is_none());
        assert!(plan(3, PromptContext::Unknown, true).is_none());
    }
    #[test]
    fn symbolic_confirm_aliases_are_distinct_without_long_text() {
        let a = plan(30, PromptContext::Unknown, true).unwrap();
        let menu = plan(30, PromptContext::Menu, true).unwrap();
        assert!(a.paint.len() > menu.paint.len());
        assert!(a.paint.iter().any(|p| matches!(p.shape, Shape::Polygon(_))));
    }
}
