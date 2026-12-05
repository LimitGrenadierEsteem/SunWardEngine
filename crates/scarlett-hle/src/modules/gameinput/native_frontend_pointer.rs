//! Pointer decisions for the native frontend bridge.
//! This module never calls guest code. The caller consumes a decision even when
//! the point hits no eligible item; a blank click cannot be replayed later.
use super::native_input::FrontendPointer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Route {
    pub owner: usize,
    pub screen: usize,
    pub state: usize,
    pub root: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scope {
    route: Route,
    window: usize,
    focus_epoch: u64,
    capture_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Decision {
    pub pointer: FrontendPointer,
    pub hover: bool,
    pub press: bool,
}

#[derive(Default)]
pub(super) struct State {
    scope: Option<Scope>,
    last: Option<FrontendPointer>,
    armed: bool,
}

impl State {
    pub(super) fn invalidate(&mut self) {
        self.scope = None;
        self.last = None;
        self.armed = false;
    }

    /// Generic input-map hooks can observe several independent UI owners.
    /// A failed unrelated scope must not disarm the current menu's gesture.
    pub(super) fn invalidate_owner(&mut self, owner: usize) {
        if self.scope.is_some_and(|scope| scope.route.owner == owner) {
            self.invalidate();
        }
    }

    pub(super) fn advance(&mut self, pointer: FrontendPointer, route: Route) -> Decision {
        let scope = Scope {
            route,
            window: pointer.window,
            focus_epoch: pointer.focus_epoch,
            capture_epoch: pointer.capture_epoch,
        };
        let baseline = self.scope != Some(scope)
            || self.last.is_none()
            || self
                .last
                .is_some_and(|last| pointer.generation < last.generation);
        if baseline {
            self.scope = Some(scope);
            self.last = Some(pointer);
            self.armed = !pointer.left_down;
            return Decision {
                pointer,
                hover: !pointer.left_down,
                press: false,
            };
        }
        let last = self.last.unwrap();
        if pointer.generation == last.generation {
            return Decision {
                pointer,
                hover: false,
                press: false,
            };
        }
        let moved = pointer.x != last.x || pointer.y != last.y;
        let press = self.armed && !last.left_down && pointer.left_down && pointer.left_pressed;
        if !pointer.left_down {
            self.armed = true;
        }
        self.last = Some(pointer);
        Decision {
            pointer,
            hover: moved || press,
            press,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn point(generation: u64, down: bool) -> FrontendPointer {
        FrontendPointer {
            window: 1,
            focus_epoch: 2,
            capture_epoch: 3,
            generation,
            x: 0.25,
            y: 0.5,
            left_down: down,
            left_pressed: down,
        }
    }
    fn route(screen: usize) -> Route {
        Route {
            owner: 10,
            screen,
            state: 40,
            root: 30,
        }
    }

    #[test]
    fn one_click_is_consumed_even_if_the_caller_finds_no_target() {
        let mut state = State::default();
        assert!(!state.advance(point(1, false), route(20)).press);
        let blank_click = state.advance(point(2, true), route(20));
        assert!(blank_click.press);
        assert!(!state.advance(point(2, true), route(20)).press);
        assert!(!state.advance(point(3, true), route(20)).press);
        assert!(!state.advance(point(4, false), route(20)).press);
        assert!(state.advance(point(5, true), route(20)).press);
    }

    #[test]
    fn held_press_cannot_click_through_a_screen_change_or_refocus() {
        let mut state = State::default();
        state.advance(point(1, false), route(20));
        assert!(state.advance(point(2, true), route(20)).press);
        assert!(!state.advance(point(2, true), route(21)).press);
        assert!(!state.advance(point(3, true), route(21)).press);
        let modal = Route {
            state: 41,
            ..route(21)
        };
        assert!(!state.advance(point(4, true), modal).press);
        state.invalidate();
        assert!(!state.advance(point(4, true), route(21)).press);
        state.advance(point(5, false), route(21));
        assert!(state.advance(point(6, true), route(21)).press);
    }

    #[test]
    fn stationary_pointer_does_not_override_later_keyboard_selection() {
        let mut state = State::default();
        assert!(state.advance(point(1, false), route(20)).hover);
        assert!(!state.advance(point(1, false), route(20)).hover);
        let mut moved = point(2, false);
        moved.y = 0.7;
        assert!(state.advance(moved, route(20)).hover);
        assert!(!state.advance(moved, route(20)).hover);
    }

    #[test]
    fn an_unrelated_map_does_not_disarm_but_a_lost_owner_does() {
        let mut state = State::default();
        state.advance(point(1, false), route(20));
        state.invalidate_owner(999);
        assert!(state.advance(point(2, true), route(20)).press);
        state.advance(point(3, false), route(20));
        state.invalidate_owner(10);
        assert!(!state.advance(point(4, true), route(20)).press);
    }

    #[test]
    fn missing_press_edge_or_generation_rollback_cannot_activate() {
        let mut state = State::default();
        state.advance(point(10, false), route(20));
        let mut missing = point(11, true);
        missing.left_pressed = false;
        assert!(!state.advance(missing, route(20)).press);
        assert!(!state.advance(point(1, true), route(20)).press);
    }
}
