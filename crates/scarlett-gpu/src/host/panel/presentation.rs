//! Pure monitor layout and transition state. No window, GPU or input APIs.

pub(super) const ANIMATION_DURATION_MS: u64 = 200;
pub(super) const EDGE_MARGIN: i32 = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub(super) enum DetailLevel {
    Basic = 0,
    Standard = 1,
    Detailed = 2,
}

impl DetailLevel {
    // Each view contains only its own sections, plus a shared keyboard footer.
    pub(super) const fn height(self) -> i32 {
        match self {
            Self::Basic => 226,
            Self::Standard => 482,
            Self::Detailed => 746,
        }
    }

    pub(super) const fn name(self) -> &'static str {
        match self { Self::Basic => "FPS", Self::Standard => "Overview", Self::Detailed => "Details" }
    }

    pub(super) const fn next(self) -> Self {
        match self { Self::Basic => Self::Standard, Self::Standard => Self::Detailed, Self::Detailed => Self::Basic }
    }

    pub(super) const fn footer_y(self) -> i32 {
        self.height() - 24
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub(super) enum DockSide {
    Left = 0,
    Right = 1,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Options {
    pub(super) detail: DetailLevel,
    pub(super) dock: DockSide,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            detail: DetailLevel::Detailed,
            dock: DockSide::Right,
        }
    }
}

impl Options {
    pub(super) fn from_raw(detail: u32, dock: u32) -> Option<Self> {
        let detail = match detail {
            0 => DetailLevel::Basic,
            1 => DetailLevel::Standard,
            2 => DetailLevel::Detailed,
            _ => return None,
        };
        let dock = match dock {
            0 => DockSide::Left,
            1 => DockSide::Right,
            _ => return None,
        };
        Some(Self { detail, dock })
    }
}

/// A persistent transition, reused for every visibility change. The target is
/// independent of phase: reversing changes direction without restarting it.
#[derive(Debug, Default)]
pub(super) struct SlideAnimation {
    phase_ms: u64,
    last_ms: u64,
    target_shown: bool,
}

impl SlideAnimation {
    pub(super) fn reset(&mut self, shown: bool, now_ms: u64) {
        self.phase_ms = if shown { ANIMATION_DURATION_MS } else { 0 };
        self.last_ms = now_ms;
        self.target_shown = shown;
    }

    pub(super) fn set_target(&mut self, shown: bool, now_ms: u64) {
        // Consume time in the previous direction before accepting a new edge.
        self.sample(now_ms);
        self.target_shown = shown;
    }

    pub(super) fn sample(&mut self, now_ms: u64) -> f64 {
        if now_ms > self.last_ms {
            let elapsed = now_ms - self.last_ms;
            self.last_ms = now_ms;
            let remaining = if self.target_shown {
                ANIMATION_DURATION_MS - self.phase_ms
            } else {
                self.phase_ms
            };
            let step = elapsed.min(remaining);
            if self.target_shown {
                self.phase_ms += step;
            } else {
                self.phase_ms -= step;
            }
        }
        self.progress()
    }

    pub(super) fn progress(&self) -> f64 {
        let phase = self.phase_ms as f64 / ANIMATION_DURATION_MS as f64;
        phase * phase * (3.0 - 2.0 * phase)
    }

    pub(super) fn active(&self) -> bool {
        self.phase_ms != if self.target_shown { ANIMATION_DURATION_MS } else { 0 }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ClientRect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

impl ClientRect {
    pub(super) fn has_space(self) -> bool {
        let margins = 2 * i64::from(EDGE_MARGIN);
        i64::from(self.right) - i64::from(self.left) > margins
            && i64::from(self.bottom) - i64::from(self.top) > margins
    }
}

/// Visible popup bounds plus the fitted full-card size and drawing origin.
/// First scale the complete source card to card_width/card_height, then clip
/// that bitmap at draw_x/draw_y into this viewport. At the shown endpoint all
/// content, including the footer and rounded corners, fits inside the margins.
/// During a slide, only the part crossing the game client edge is clipped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Frame {
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) width: i32,
    pub(super) height: i32,
    pub(super) draw_x: i32,
    pub(super) draw_y: i32,
    pub(super) card_width: i32,
    pub(super) card_height: i32,
}

/// Fit without upscaling. The constrained axis is exact; the other is rounded
/// down to whole pixels, with a one-pixel minimum for a nonempty client inset.
/// Both products are bounded by i32::MAX squared after the min operations.
fn fitted_card(client: ClientRect, card_width: i32, card_height: i32) -> Option<(i32, i32)> {
    if !client.has_space() || card_width <= 0 || card_height <= 0 {
        return None;
    }
    let margins = 2 * i64::from(EDGE_MARGIN);
    let source_width = i64::from(card_width);
    let source_height = i64::from(card_height);
    let available_width = (i64::from(client.right) - i64::from(client.left) - margins)
        .min(source_width);
    let available_height = (i64::from(client.bottom) - i64::from(client.top) - margins)
        .min(source_height);
    let (width, height) = if available_width * source_height <= available_height * source_width {
        (available_width, (source_height * available_width / source_width).max(1))
    } else {
        ((source_width * available_height / source_height).max(1), available_height)
    };
    Some((width as i32, height as i32))
}

pub(super) fn frame_layout(
    client: ClientRect,
    card_width: i32,
    card_height: i32,
    dock: DockSide,
    progress: f64,
) -> Option<Frame> {
    if !progress.is_finite() {
        return None;
    }
    let (card_width, card_height) = fitted_card(client, card_width, card_height)?;
    let progress = progress.clamp(0.0, 1.0);
    if progress == 0.0 {
        return None;
    }
    // Calculate in i64: monitors can use negative desktop coordinates, and an
    // offscreen full card may begin just beyond an i32 coordinate endpoint.
    let left = i64::from(client.left);
    let right = i64::from(client.right);
    let top = i64::from(client.top);
    let bottom = i64::from(client.bottom);
    let width = i64::from(card_width);
    let height = i64::from(card_height);
    let margin = i64::from(EDGE_MARGIN);
    let (hidden_x, shown_x) = match dock {
        DockSide::Left => (left - width, left + margin),
        DockSide::Right => (right, right - width - margin),
    };
    let card_x = hidden_x + ((shown_x - hidden_x) as f64 * progress).round() as i64;
    let card_y = top + margin;
    let x = card_x.max(left);
    let y = card_y.max(top);
    let end_x = (card_x + width).min(right);
    let end_y = (card_y + height).min(bottom);
    if end_x <= x || end_y <= y {
        return None;
    }
    // The intersection is inside an i32 client rect. Its dimensions and draw
    // offsets are bounded by the positive i32 card dimensions above.
    Some(Frame {
        x: x as i32,
        y: y as i32,
        width: (end_x - x) as i32,
        height: (end_y - y) as i32,
        draw_x: (card_x - x) as i32,
        draw_y: (card_y - y) as i32,
        card_width,
        card_height,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client() -> ClientRect {
        ClientRect { left: 100, top: 200, right: 1300, bottom: 1000 }
    }

    fn assert_contained(frame: Frame, area: ClientRect) {
        assert!(frame.width > 0 && frame.height > 0);
        assert!(frame.card_width >= frame.width && frame.card_height >= frame.height);
        assert!(frame.x >= area.left && frame.y >= area.top);
        assert!(i64::from(frame.x) + i64::from(frame.width) <= i64::from(area.right));
        assert!(i64::from(frame.y) + i64::from(frame.height) <= i64::from(area.bottom));
        assert!(frame.draw_x <= 0 && frame.draw_y <= 0);
        assert!(i64::from(frame.draw_x) + i64::from(frame.card_width) >= i64::from(frame.width));
        assert!(i64::from(frame.draw_y) + i64::from(frame.card_height) >= i64::from(frame.height));
    }

    fn assert_fully_fitted(frame: Frame, area: ClientRect, source_width: i32, source_height: i32) {
        assert_contained(frame, area);
        let margin = i64::from(EDGE_MARGIN);
        assert_eq!(frame.width, frame.card_width);
        assert_eq!(frame.height, frame.card_height);
        assert_eq!((frame.draw_x, frame.draw_y), (0, 0));
        assert!(i64::from(frame.x) - i64::from(area.left) >= margin);
        assert!(i64::from(frame.y) - i64::from(area.top) >= margin);
        assert!(i64::from(area.right) - i64::from(frame.x) - i64::from(frame.width) >= margin);
        assert!(i64::from(area.bottom) - i64::from(frame.y) - i64::from(frame.height) >= margin);
        assert!(frame.card_width <= source_width && frame.card_height <= source_height);
        // Uniform scale is preserved to within one rounded physical pixel.
        let ratio_error = (i64::from(frame.card_width) * i64::from(source_height)
            - i64::from(frame.card_height) * i64::from(source_width)).abs();
        assert!(ratio_error <= i64::from(source_width.max(source_height)));
    }

    #[test]
    fn options_validate_all_enum_values_and_keep_legacy_defaults() {
        assert_eq!(Options::default(), Options { detail: DetailLevel::Detailed, dock: DockSide::Right });
        for detail in 0..=2 {
            for dock in 0..=1 {
                let options = Options::from_raw(detail, dock).unwrap();
                assert_eq!(options.detail as u32, detail);
                assert_eq!(options.dock as u32, dock);
            }
        }
        for bad in [3, 10, u32::MAX] {
            assert!(Options::from_raw(bad, 0).is_none());
        }
        for bad in [2, 10, u32::MAX] {
            assert!(Options::from_raw(2, bad).is_none());
        }
    }

    #[test]
    fn view_cycle_retains_three_compatible_modes() {
        assert_eq!(DetailLevel::Basic.next(), DetailLevel::Standard);
        assert_eq!(DetailLevel::Standard.next(), DetailLevel::Detailed);
        assert_eq!(DetailLevel::Detailed.next(), DetailLevel::Basic);
        assert_eq!(DetailLevel::Standard.name(), "Overview");
    }

    #[test]
    fn detail_heights_preserve_sections_and_footer() {
        assert_eq!(DetailLevel::Basic.height(), 226);
        assert_eq!(DetailLevel::Standard.height(), 482);
        assert_eq!(DetailLevel::Detailed.height(), 746);
        assert_eq!(DetailLevel::Basic.footer_y(), 202);
        assert_eq!(DetailLevel::Standard.footer_y(), 458);
        assert_eq!(DetailLevel::Detailed.footer_y(), 722);
    }

    #[test]
    fn initial_show_has_intermediate_frames_and_exact_endpoint() {
        let mut animation = SlideAnimation::default();
        assert_eq!(animation.progress(), 0.0);
        assert!(!animation.active());
        animation.set_target(true, 1000);
        assert_eq!(animation.progress(), 0.0);
        assert!(animation.active());
        assert_eq!(animation.sample(1050), 0.15625);
        assert_eq!(animation.sample(1100), 0.5);
        assert_eq!(animation.sample(1150), 0.84375);
        assert_eq!(animation.sample(1200), 1.0);
        assert!(!animation.active());
    }

    #[test]
    fn every_show_and_hide_animates_without_recreating_state() {
        let mut animation = SlideAnimation::default();
        for cycle in 0..8 {
            let now = 1000 + cycle * 600;
            animation.set_target(true, now);
            assert_eq!(animation.progress(), 0.0);
            assert_eq!(animation.sample(now + 100), 0.5);
            assert_eq!(animation.sample(now + 200), 1.0);
            assert!(!animation.active());
            animation.set_target(false, now + 300);
            assert_eq!(animation.progress(), 1.0);
            assert_eq!(animation.sample(now + 400), 0.5);
            assert_eq!(animation.sample(now + 500), 0.0);
            assert!(!animation.active());
        }
    }

    #[test]
    fn reversing_twice_keeps_the_current_position() {
        let mut animation = SlideAnimation::default();
        animation.set_target(true, 1000);
        let opening = animation.sample(1080);
        assert!(opening > 0.0 && opening < 1.0);
        animation.set_target(false, 1080);
        assert_eq!(animation.progress(), opening);
        let closing = animation.sample(1120);
        assert!(closing > 0.0 && closing < opening);
        animation.set_target(true, 1120);
        assert_eq!(animation.progress(), closing);
        assert_eq!(animation.sample(1180), 0.5);
        assert_eq!(animation.sample(1280), 1.0);
    }

    #[test]
    fn a_reversal_first_accounts_for_elapsed_time() {
        let mut animation = SlideAnimation::default();
        animation.set_target(true, 1000);
        animation.sample(1050);
        animation.set_target(false, 1100);
        assert_eq!(animation.progress(), 0.5);
        assert_eq!(animation.sample(1150), 0.15625);
        assert_eq!(animation.sample(1200), 0.0);
    }

    #[test]
    fn duplicate_or_backwards_time_does_not_advance_or_rewind() {
        let mut animation = SlideAnimation::default();
        animation.set_target(true, 1000);
        assert_eq!(animation.sample(1100), 0.5);
        assert_eq!(animation.sample(1050), 0.5);
        assert_eq!(animation.sample(1100), 0.5);
        animation.set_target(false, 1080);
        assert_eq!(animation.progress(), 0.5);
        assert_eq!(animation.sample(1150), 0.15625);
        assert_eq!(animation.sample(1200), 0.0);
    }

    #[test]
    fn completed_idle_does_not_produce_new_frames() {
        let mut animation = SlideAnimation::default();
        animation.reset(true, 500);
        for now in [500, 501, 1000, 1_000_000, u64::MAX] {
            assert_eq!(animation.sample(now), 1.0);
            assert!(!animation.active());
        }
        animation.reset(false, 500);
        for now in [500, 501, 1000, 1_000_000, u64::MAX] {
            assert_eq!(animation.sample(now), 0.0);
            assert!(!animation.active());
        }
    }

    #[test]
    fn small_samples_and_large_elapsed_times_are_bounded() {
        let mut animation = SlideAnimation::default();
        animation.set_target(true, 1000);
        let mut previous = 0.0;
        for offset in 1..ANIMATION_DURATION_MS {
            let current = animation.sample(1000 + offset);
            assert!(current > previous && current < 1.0);
            previous = current;
        }
        assert_eq!(animation.sample(1200), 1.0);
        animation.set_target(false, 1200);
        assert_eq!(animation.sample(u64::MAX), 0.0);
        assert!(!animation.active());
    }

    #[test]
    fn eligibility_reset_hides_immediately_and_reentry_animates() {
        let mut animation = SlideAnimation::default();
        animation.set_target(true, 1000);
        animation.sample(1100);
        animation.reset(false, 1100);
        assert_eq!(animation.progress(), 0.0);
        assert!(!animation.active());
        animation.set_target(true, 4000);
        assert_eq!(animation.progress(), 0.0);
        assert_eq!(animation.sample(4100), 0.5);
    }

    #[test]
    fn both_edges_end_at_the_eight_pixel_inset() {
        let left = frame_layout(client(), 320, 532, DockSide::Left, 1.0).unwrap();
        let right = frame_layout(client(), 320, 532, DockSide::Right, 1.0).unwrap();
        assert_eq!(left, Frame { x: 108, y: 208, width: 320, height: 532, draw_x: 0, draw_y: 0, card_width: 320, card_height: 532 });
        assert_eq!(right, Frame { x: 972, y: 208, width: 320, height: 532, draw_x: 0, draw_y: 0, card_width: 320, card_height: 532 });
    }

    #[test]
    fn half_open_cards_slide_and_are_clipped_at_the_selected_edge() {
        let left = frame_layout(client(), 320, 532, DockSide::Left, 0.5).unwrap();
        let right = frame_layout(client(), 320, 532, DockSide::Right, 0.5).unwrap();
        assert_eq!(left.x, client().left);
        assert_eq!(left.width, 164);
        assert_eq!(left.draw_x, -156);
        assert_eq!(right.x, 1136);
        assert_eq!(right.width, 164);
        assert_eq!(right.draw_x, 0);
        assert_contained(left, client());
        assert_contained(right, client());
    }

    #[test]
    fn every_partial_frame_is_inside_the_client_and_moves_monotonically() {
        for side in [DockSide::Left, DockSide::Right] {
            let mut last_full_x = None;
            let mut last_width = 0;
            for step in 1..=200 {
                let progress = f64::from(step) / 200.0;
                if let Some(frame) = frame_layout(client(), 320, 532, side, progress) {
                    assert_contained(frame, client());
                    assert!(frame.width >= last_width && frame.width <= 320);
                    let full_x = i64::from(frame.x) + i64::from(frame.draw_x);
                    if let Some(last) = last_full_x {
                        match side {
                            DockSide::Left => assert!(full_x >= last),
                            DockSide::Right => assert!(full_x <= last),
                        }
                    }
                    last_full_x = Some(full_x);
                    last_width = frame.width;
                }
            }
        }
    }

    #[test]
    fn reversing_preserves_the_presented_frame_on_either_edge() {
        for side in [DockSide::Left, DockSide::Right] {
            let mut animation = SlideAnimation::default();
            animation.set_target(true, 1000);
            let progress = animation.sample(1080);
            let before = frame_layout(client(), 320, 532, side, progress);
            animation.set_target(false, 1080);
            assert_eq!(frame_layout(client(), 320, 532, side, animation.progress()), before);
        }
    }

    #[test]
    fn all_detail_levels_change_the_actual_window_height() {
        for detail in [DetailLevel::Basic, DetailLevel::Standard, DetailLevel::Detailed] {
            for side in [DockSide::Left, DockSide::Right] {
                let frame = frame_layout(client(), 320, detail.height(), side, 1.0).unwrap();
                assert_eq!(frame.height, detail.height());
                assert_contained(frame, client());
            }
        }
    }

    #[test]
    fn small_clients_fit_all_content_and_clip_only_during_animation() {
        let area = ClientRect { left: -100, top: -50, right: -40, bottom: 30 };
        for side in [DockSide::Left, DockSide::Right] {
            for step in 1..=100 {
                if let Some(frame) = frame_layout(area, 320, 532, side, f64::from(step) / 100.0) {
                    assert_contained(frame, area);
                    assert_eq!((frame.card_width, frame.card_height), (38, 64));
                    assert!(frame.width <= 38 && frame.height == 64);
                }
            }
            let shown = frame_layout(area, 320, 532, side, 1.0).unwrap();
            assert_fully_fitted(shown, area, 320, 532);
        }
    }

    #[test]
    fn fit_uses_the_limiting_axis_and_never_enlarges_the_source() {
        let cases = [
            (336, 548, 320, 532), // Exact fit with both margins.
            (335, 548, 319, 530), // Width limited by one pixel.
            (336, 547, 319, 531), // Height limited by one pixel.
            (176, 800, 160, 266), // Half width, preserving the footer.
            (800, 282, 160, 266), // Half height.
            (1600, 1200, 320, 532), // No upscaling for large windows.
        ];
        for (width, height, fitted_width, fitted_height) in cases {
            let area = ClientRect { left: 10, top: 20, right: 10 + width, bottom: 20 + height };
            for side in [DockSide::Left, DockSide::Right] {
                let shown = frame_layout(area, 320, 532, side, 1.0).unwrap();
                assert_eq!((shown.card_width, shown.card_height), (fitted_width, fitted_height));
                assert_fully_fitted(shown, area, 320, 532);
            }
        }
    }

    #[test]
    fn fitted_endpoints_cover_all_detail_levels_and_awkward_aspect_ratios() {
        for detail in [DetailLevel::Basic, DetailLevel::Standard, DetailLevel::Detailed] {
            for width in [17, 18, 19, 31, 60, 101, 175, 319, 335, 336, 337, 1600] {
                for height in [17, 18, 19, 31, 80, 107, 281, 283, 393, 531, 548, 1200] {
                    let area = ClientRect { left: -2000, top: -1000, right: -2000 + width, bottom: -1000 + height };
                    for side in [DockSide::Left, DockSide::Right] {
                        let shown = frame_layout(area, 320, detail.height(), side, 1.0).unwrap();
                        assert_fully_fitted(shown, area, 320, detail.height());
                        for step in [1, 25, 50, 75, 99] {
                            if let Some(partial) = frame_layout(area, 320, detail.height(), side, f64::from(step) / 100.0) {
                                assert_contained(partial, area);
                                assert_eq!((partial.card_width, partial.card_height), (shown.card_width, shown.card_height));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn clients_without_a_positive_inset_hide_instead_of_losing_margins() {
        for width in 0..=2 * EDGE_MARGIN {
            let area = ClientRect { left: 30, top: 40, right: 30 + width, bottom: 1000 };
            assert!(!area.has_space());
            assert!(frame_layout(area, 320, 532, DockSide::Left, 1.0).is_none());
        }
        for height in 0..=2 * EDGE_MARGIN {
            let area = ClientRect { left: 30, top: 40, right: 1000, bottom: 40 + height };
            assert!(!area.has_space());
            assert!(frame_layout(area, 320, 532, DockSide::Right, 1.0).is_none());
        }
        let smallest = ClientRect { left: 30, top: 40, right: 47, bottom: 57 };
        for side in [DockSide::Left, DockSide::Right] {
            let shown = frame_layout(smallest, 320, 532, side, 1.0).unwrap();
            assert_eq!((shown.card_width, shown.card_height), (1, 1));
            assert_fully_fitted(shown, smallest, 320, 532);
        }
    }

    #[test]
    fn resizing_during_motion_refits_without_resetting_or_reversing_animation() {
        for side in [DockSide::Left, DockSide::Right] {
            let mut animation = SlideAnimation::default();
            animation.set_target(true, 1000);
            let phase = animation.sample(1100);
            let wide = frame_layout(client(), 320, 532, side, phase).unwrap();
            let small = ClientRect { left: 100, top: 200, right: 276, bottom: 500 };
            let resized = frame_layout(small, 320, 532, side, phase).unwrap();
            assert_eq!((wide.card_width, wide.card_height), (320, 532));
            assert_eq!((resized.card_width, resized.card_height), (160, 266));
            assert_eq!(animation.progress(), phase);
            assert_contained(resized, small);
            animation.set_target(false, 1100);
            assert_eq!(frame_layout(small, 320, 532, side, animation.progress()), Some(resized));
            animation.set_target(true, 1100);
            assert_eq!(frame_layout(small, 320, 532, side, animation.progress()), Some(resized));
            let shown = frame_layout(small, 320, 532, side, animation.sample(1200)).unwrap();
            assert_fully_fitted(shown, small, 320, 532);
        }
    }

    #[test]
    fn negative_desktop_coordinates_are_not_treated_as_unsigned() {
        let area = ClientRect { left: -1600, top: 200, right: -400, bottom: 1000 };
        let left = frame_layout(area, 320, 532, DockSide::Left, 1.0).unwrap();
        let right = frame_layout(area, 320, 532, DockSide::Right, 1.0).unwrap();
        assert_eq!(left.x, -1592);
        assert_eq!(right.x, -728);
        assert_contained(left, area);
        assert_contained(right, area);
    }

    #[test]
    fn hidden_invalid_and_nonfinite_layouts_do_not_create_a_window_rectangle() {
        for side in [DockSide::Left, DockSide::Right] {
            for progress in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(frame_layout(client(), 320, 532, side, progress).is_none());
            }
            assert_eq!(frame_layout(client(), 320, 532, side, 1.5), frame_layout(client(), 320, 532, side, 1.0));
            assert!(frame_layout(client(), 0, 532, side, 1.0).is_none());
            assert!(frame_layout(client(), 320, -1, side, 1.0).is_none());
            assert!(frame_layout(ClientRect { right: 100, ..client() }, 320, 532, side, 1.0).is_none());
            assert!(frame_layout(ClientRect { bottom: 208, ..client() }, 320, 532, side, 1.0).is_none());
        }
    }

    #[test]
    fn extreme_coordinates_use_wide_intermediates() {
        let area = ClientRect { left: i32::MIN, top: i32::MIN, right: i32::MAX, bottom: i32::MAX };
        for side in [DockSide::Left, DockSide::Right] {
            for step in 1..=10 {
                let frame = frame_layout(area, i32::MAX, i32::MAX, side, f64::from(step) / 10.0).unwrap();
                assert_contained(frame, area);
            }
        }
    }
}
