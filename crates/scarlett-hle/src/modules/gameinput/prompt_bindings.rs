//! Pure PC prompt binding policy for verified Xbox v1.0.2.1 icon IDs.
//!
//! This module describes existing input bindings. It does not remap input,
//! inspect action names, select a UI movie, or render/modify guest objects.
//! A caller must establish Menu/Gameplay context independently. Unknown context
//! deliberately has no preferred choice when several bindings are possible.
//!
//! Evidence: the guest GameInput poll at RVA 0x7a4150, physical getter
//! 0x51a4590/table 0x6766f50, and icon converter 0x1b4e7c0/table 0x619d170.
//! Composite IDs are verified in 0x22d70d0. PC choices come from gameinput.rs
//! KBM_BUTTONS, fallback_for and Host::mouse_pad.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PromptContext {
    Menu,
    Gameplay,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    Up,
    Right,
    Down,
    Left,
}

/// Shift and Control each include either physical side of that modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Keycap {
    Character(char),
    Enter,
    Backspace,
    Shift,
    Space,
    Tab,
    Control,
    CapsLock,
    Escape,
    Arrow(Direction),
}

/// A spatial group of direction keys, not a simultaneous key chord.
/// Missing directions are intentionally absent from an axis-only prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KeyCluster {
    pub up: Option<Keycap>,
    pub right: Option<Keycap>,
    pub down: Option<Keycap>,
    pub left: Option<Keycap>,
}

impl KeyCluster {
    const fn directions(up: Keycap, right: Keycap, down: Keycap, left: Keycap) -> Self {
        Self {
            up: Some(up),
            right: Some(right),
            down: Some(down),
            left: Some(left),
        }
    }

    const fn horizontal(left: Keycap, right: Keycap) -> Self {
        Self {
            up: None,
            right: Some(right),
            down: None,
            left: Some(left),
        }
    }

    const fn vertical(up: Keycap, down: Keycap) -> Self {
        Self {
            up: Some(up),
            right: None,
            down: Some(down),
            left: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    Horizontal,
    Vertical,
    Both,
}

/// Compact data for a native keycap, mouse symbol or spatial key cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Glyph {
    Keycap(Keycap),
    KeyCluster(KeyCluster),
    MouseButton(MouseButton),
    MouseMovement(Axis),
}

/// Availability relative to mouse capture only. Foreground, modal and text
/// focus guards remain the responsibility of the existing input backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Activation {
    Always,
    PointerCaptured,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Binding {
    pub glyph: Glyph,
    pub activation: Activation,
}

impl Binding {
    pub const fn available(self, pointer_captured: bool) -> bool {
        match self.activation {
            Activation::Always => true,
            Activation::PointerCaptured => pointer_captured,
        }
    }
}

/// All choices are truthful existing aliases; they are alternatives, not a
/// sequence or chord. The preferred index selects from choices and is absent
/// when context does not justify one alias. A renderer may decline that case.
/// Mouse choices retain an explicit capture requirement even in known context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingDescriptor {
    pub choices: &'static [Binding],
    pub preferred: Option<usize>,
}

impl BindingDescriptor {
    pub fn preferred_binding(self) -> Option<Binding> {
        self.preferred
            .and_then(|index| self.choices.get(index).copied())
    }

    /// Does not silently choose a different alias or infer pointer ownership.
    pub fn preferred_available(self, pointer_captured: bool) -> Option<Binding> {
        self.preferred_binding()
            .filter(|binding| binding.available(pointer_captured))
    }
}

const fn key(keycap: Keycap) -> Binding {
    Binding {
        glyph: Glyph::Keycap(keycap),
        activation: Activation::Always,
    }
}

const fn cluster(keys: KeyCluster) -> Binding {
    Binding {
        glyph: Glyph::KeyCluster(keys),
        activation: Activation::Always,
    }
}

const fn mouse_button(button: MouseButton) -> Binding {
    Binding {
        glyph: Glyph::MouseButton(button),
        activation: Activation::PointerCaptured,
    }
}

const fn mouse_movement(axis: Axis) -> Binding {
    Binding {
        glyph: Glyph::MouseMovement(axis),
        activation: Activation::PointerCaptured,
    }
}

const UP: Keycap = Keycap::Arrow(Direction::Up);
const RIGHT: Keycap = Keycap::Arrow(Direction::Right);
const DOWN: Keycap = Keycap::Arrow(Direction::Down);
const LEFT: Keycap = Keycap::Arrow(Direction::Left);

const WASD: KeyCluster = KeyCluster::directions(
    Keycap::Character('W'),
    Keycap::Character('D'),
    Keycap::Character('S'),
    Keycap::Character('A'),
);
const IJKL: KeyCluster = KeyCluster::directions(
    Keycap::Character('I'),
    Keycap::Character('L'),
    Keycap::Character('K'),
    Keycap::Character('J'),
);
const ARROWS: KeyCluster = KeyCluster::directions(UP, RIGHT, DOWN, LEFT);
const DPAD_LETTERS: KeyCluster = KeyCluster::directions(
    Keycap::Character('M'),
    Keycap::Character('E'),
    Keycap::Character('Z'),
    Keycap::Character('G'),
);

const PAD_UP: &[Binding] = &[key(UP), key(Keycap::Character('M'))];
const PAD_RIGHT: &[Binding] = &[key(RIGHT), key(Keycap::Character('E'))];
const PAD_DOWN: &[Binding] = &[key(DOWN), key(Keycap::Character('Z'))];
const PAD_LEFT: &[Binding] = &[key(LEFT), key(Keycap::Character('G'))];
const PAD_ALL: &[Binding] = &[cluster(ARROWS), cluster(DPAD_LETTERS)];
const PAD_VERTICAL: &[Binding] = &[
    cluster(KeyCluster::vertical(UP, DOWN)),
    cluster(KeyCluster::vertical(
        Keycap::Character('M'),
        Keycap::Character('Z'),
    )),
];
const PAD_HORIZONTAL: &[Binding] = &[
    cluster(KeyCluster::horizontal(LEFT, RIGHT)),
    cluster(KeyCluster::horizontal(
        Keycap::Character('G'),
        Keycap::Character('E'),
    )),
];

const PAD_A: &[Binding] = &[key(Keycap::Shift), key(Keycap::Enter)];
const PAD_B: &[Binding] = &[key(Keycap::Character('R')), key(Keycap::Backspace)];
const PAD_X: &[Binding] = &[key(Keycap::Space), key(Keycap::Character('X'))];
const PAD_Y: &[Binding] = &[key(Keycap::Character('F'))];
const PAD_LB: &[Binding] = &[key(Keycap::Tab)];
const PAD_RB: &[Binding] = &[key(Keycap::Character('Q'))];
const PAD_LT: &[Binding] = &[mouse_button(MouseButton::Right)];
const PAD_RT: &[Binding] = &[mouse_button(MouseButton::Left)];
const PAD_L3: &[Binding] = &[key(Keycap::Control)];
const PAD_R3: &[Binding] = &[
    key(Keycap::Character('C')),
    key(Keycap::CapsLock),
    key(Keycap::Character('H')),
    mouse_button(MouseButton::Middle),
];
const PAD_VIEW: &[Binding] = &[key(Keycap::Character('V'))];
const PAD_MENU: &[Binding] = &[key(Keycap::Escape), key(Keycap::Character('P'))];

const LEFT_STICK: &[Binding] = &[cluster(WASD)];
const LEFT_X: &[Binding] = &[cluster(KeyCluster::horizontal(
    Keycap::Character('A'),
    Keycap::Character('D'),
))];
const LEFT_Y: &[Binding] = &[cluster(KeyCluster::vertical(
    Keycap::Character('W'),
    Keycap::Character('S'),
))];
const RIGHT_STICK: &[Binding] = &[mouse_movement(Axis::Both), cluster(IJKL)];
const RIGHT_X: &[Binding] = &[
    mouse_movement(Axis::Horizontal),
    cluster(KeyCluster::horizontal(
        Keycap::Character('J'),
        Keycap::Character('L'),
    )),
];
const RIGHT_Y: &[Binding] = &[
    mouse_movement(Axis::Vertical),
    cluster(KeyCluster::vertical(
        Keycap::Character('I'),
        Keycap::Character('K'),
    )),
];

/// Look up a verified native platform_xbsx.input_icons.Main_Button_N ID.
///
/// Menu A/B use Enter/Backspace; Gameplay uses Shift/R. D-pad choices use
/// arrows in menus and their mapped letter aliases in gameplay. All aliases
/// remain available as data. No arbitrary INPUT/ACTION token is interpreted.
///
/// Directional stick IDs with unverified polarity, rotation/animation IDs and
/// other unknown symbols return None. Their native presentation must be kept.
pub fn lookup(glyph_id: u32, context: PromptContext) -> Option<BindingDescriptor> {
    let (choices, menu, gameplay) = match glyph_id {
        4 => (PAD_UP, 0, 1),
        7 => (PAD_RIGHT, 0, 1),
        5 => (PAD_DOWN, 0, 1),
        6 => (PAD_LEFT, 0, 1),
        9 => (PAD_ALL, 0, 1),
        10 => (PAD_VERTICAL, 0, 1),
        11 => (PAD_HORIZONTAL, 0, 1),
        30 => (PAD_A, 1, 0),
        31 => (PAD_B, 1, 0),
        32 => (PAD_X, 0, 0),
        33 => (PAD_Y, 0, 0),
        34 => (PAD_LB, 0, 0),
        35 => (PAD_LT, 0, 0),
        16 => (PAD_L3, 0, 0),
        36 => (PAD_RB, 0, 0),
        37 => (PAD_RT, 0, 0),
        25 => (PAD_R3, 0, 0),
        39 => (PAD_VIEW, 0, 0),
        38 => (PAD_MENU, 0, 0),
        17 => (LEFT_STICK, 0, 0),
        19 => (LEFT_X, 0, 0),
        18 => (LEFT_Y, 0, 0),
        26 => (RIGHT_STICK, 0, 0),
        28 => (RIGHT_X, 0, 0),
        27 => (RIGHT_Y, 0, 0),
        _ => return None,
    };
    let preferred = match context {
        PromptContext::Menu => Some(menu),
        PromptContext::Gameplay => Some(gameplay),
        PromptContext::Unknown if choices.len() == 1 => Some(0),
        PromptContext::Unknown => None,
    };
    Some(BindingDescriptor { choices, preferred })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected(id: u32, context: PromptContext) -> Binding {
        lookup(id, context).unwrap().preferred_binding().unwrap()
    }

    #[test]
    fn confirm_and_back_follow_explicit_context() {
        assert_eq!(selected(30, PromptContext::Menu), key(Keycap::Enter));
        assert_eq!(selected(31, PromptContext::Menu), key(Keycap::Backspace));
        assert_eq!(selected(30, PromptContext::Gameplay), key(Keycap::Shift));
        assert_eq!(
            selected(31, PromptContext::Gameplay),
            key(Keycap::Character('R'))
        );
    }

    #[test]
    fn unknown_does_not_guess_ambiguous_button_semantics() {
        for (id, expected) in [
            (30, &[key(Keycap::Shift), key(Keycap::Enter)][..]),
            (
                31,
                &[key(Keycap::Character('R')), key(Keycap::Backspace)][..],
            ),
            (32, &[key(Keycap::Space), key(Keycap::Character('X'))][..]),
        ] {
            let descriptor = lookup(id, PromptContext::Unknown).unwrap();
            assert_eq!(descriptor.choices, expected);
            assert_eq!(descriptor.preferred, None);
            assert_eq!(descriptor.preferred_available(true), None);
        }
        assert_eq!(
            selected(33, PromptContext::Unknown),
            key(Keycap::Character('F'))
        );
    }

    #[test]
    fn verified_gameplay_buttons_match_the_existing_pc_profile() {
        for (id, expected) in [
            (32, Keycap::Space),
            (33, Keycap::Character('F')),
            (34, Keycap::Tab),
            (36, Keycap::Character('Q')),
            (16, Keycap::Control),
            (25, Keycap::Character('C')),
            (39, Keycap::Character('V')),
            (38, Keycap::Escape),
        ] {
            assert_eq!(selected(id, PromptContext::Gameplay), key(expected));
        }
    }

    #[test]
    fn dpad_directions_keep_arrow_and_letter_aliases_distinct() {
        for (id, arrow, letter) in [
            (4, UP, 'M'),
            (7, RIGHT, 'E'),
            (5, DOWN, 'Z'),
            (6, LEFT, 'G'),
        ] {
            assert_eq!(selected(id, PromptContext::Menu), key(arrow));
            assert_eq!(
                selected(id, PromptContext::Gameplay),
                key(Keycap::Character(letter))
            );
            let unknown = lookup(id, PromptContext::Unknown).unwrap();
            assert_eq!(unknown.preferred, None);
            assert_eq!(
                unknown.choices,
                &[key(arrow), key(Keycap::Character(letter))]
            );
        }
    }

    #[test]
    fn composites_describe_positions_without_inventing_chords() {
        assert_eq!(selected(9, PromptContext::Menu), cluster(ARROWS));
        assert_eq!(selected(9, PromptContext::Gameplay), cluster(DPAD_LETTERS));
        assert_eq!(
            selected(10, PromptContext::Menu),
            cluster(KeyCluster::vertical(UP, DOWN))
        );
        assert_eq!(
            selected(11, PromptContext::Gameplay),
            cluster(KeyCluster::horizontal(
                Keycap::Character('G'),
                Keycap::Character('E')
            ))
        );
        for id in [9, 10, 11] {
            let unknown = lookup(id, PromptContext::Unknown).unwrap();
            assert_eq!(unknown.preferred, None);
            assert_eq!(unknown.choices.len(), 2);
        }
        let Glyph::KeyCluster(movement) = selected(17, PromptContext::Unknown).glyph else {
            panic!("left stick must describe the spatial WASD keys")
        };
        assert_eq!(movement.up, Some(Keycap::Character('W')));
        assert_eq!(movement.right, Some(Keycap::Character('D')));
        assert_eq!(movement.down, Some(Keycap::Character('S')));
        assert_eq!(movement.left, Some(Keycap::Character('A')));
    }

    #[test]
    fn mouse_triggers_and_look_are_never_advertised_as_uncaptured_bindings() {
        for (id, expected) in [
            (35, Glyph::MouseButton(MouseButton::Right)),
            (37, Glyph::MouseButton(MouseButton::Left)),
            (26, Glyph::MouseMovement(Axis::Both)),
            (28, Glyph::MouseMovement(Axis::Horizontal)),
            (27, Glyph::MouseMovement(Axis::Vertical)),
        ] {
            for context in [PromptContext::Menu, PromptContext::Gameplay] {
                let descriptor = lookup(id, context).unwrap();
                let selected = descriptor.preferred_binding().unwrap();
                assert_eq!(selected.glyph, expected);
                assert_eq!(selected.activation, Activation::PointerCaptured);
                assert_eq!(descriptor.preferred_available(false), None);
                assert_eq!(descriptor.preferred_available(true), Some(selected));
            }
        }
    }

    #[test]
    fn right_stick_alternatives_preserve_keyboard_fallback_without_capture() {
        for (id, expected) in [
            (26, IJKL),
            (
                28,
                KeyCluster::horizontal(Keycap::Character('J'), Keycap::Character('L')),
            ),
            (
                27,
                KeyCluster::vertical(Keycap::Character('I'), Keycap::Character('K')),
            ),
        ] {
            let unknown = lookup(id, PromptContext::Unknown).unwrap();
            assert_eq!(unknown.preferred, None);
            assert_eq!(unknown.choices.len(), 2);
            assert!(!unknown.choices[0].available(false));
            assert_eq!(unknown.choices[1], cluster(expected));
            assert!(unknown.choices[1].available(false));
        }
        let r3 = lookup(25, PromptContext::Unknown).unwrap();
        assert_eq!(r3.preferred, None);
        assert_eq!(
            r3.choices,
            &[
                key(Keycap::Character('C')),
                key(Keycap::CapsLock),
                key(Keycap::Character('H')),
                mouse_button(MouseButton::Middle),
            ]
        );
    }

    #[test]
    fn unverified_directional_and_rotation_symbols_are_not_relabelled() {
        for id in [
            0,
            1,
            2,
            3,
            8,
            12,
            13,
            14,
            15,
            20,
            21,
            22,
            23,
            24,
            29,
            40,
            58,
            59,
            u32::MAX,
        ] {
            for context in [
                PromptContext::Menu,
                PromptContext::Gameplay,
                PromptContext::Unknown,
            ] {
                assert_eq!(lookup(id, context), None);
            }
        }
    }

    #[test]
    fn descriptors_are_bounded_consistent_and_have_no_duplicate_choices() {
        let ids = [
            4, 7, 5, 6, 33, 31, 30, 32, 34, 35, 16, 36, 37, 25, 39, 38, 19, 18, 28, 27, 9, 10, 11,
            17, 26,
        ];
        for id in ids {
            for context in [
                PromptContext::Menu,
                PromptContext::Gameplay,
                PromptContext::Unknown,
            ] {
                let descriptor = lookup(id, context).unwrap();
                assert!((1..=4).contains(&descriptor.choices.len()));
                if let Some(index) = descriptor.preferred {
                    assert!(index < descriptor.choices.len());
                }
                for (index, choice) in descriptor.choices.iter().enumerate() {
                    assert!(!descriptor.choices[..index].contains(choice));
                    match choice.glyph {
                        Glyph::MouseButton(_) | Glyph::MouseMovement(_) => {
                            assert_eq!(choice.activation, Activation::PointerCaptured)
                        }
                        Glyph::Keycap(_) | Glyph::KeyCluster(_) => {
                            assert_eq!(choice.activation, Activation::Always)
                        }
                    }
                }
            }
        }
    }
}
