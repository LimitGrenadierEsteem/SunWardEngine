//! Immutable metadata used by the hot draw/dispatch binding path.
use super::Stage;

#[derive(Default)]
pub(super) struct ViewBiases([u64; 4]);
impl ViewBiases {
    pub(super) fn from_slots(slots: impl IntoIterator<Item = u8>) -> Self {
        let mut result = Self::default();
        for slot in slots {
            result.0[usize::from(slot) / 64] |= 1u64 << (slot % 64);
        }
        result
    }
    pub(super) fn contains(&self, slot: u8) -> bool {
        self.0[usize::from(slot) / 64] & (1u64 << (slot % 64)) != 0
    }
}

pub(crate) struct BindingPlan {
    pub(crate) needs_view_heap: bool,
    pub(crate) guest_mapping_params: Vec<u32>,
}
impl BindingPlan {
    pub(super) fn from_stages(stages: &[Stage]) -> Self {
        Self::new(
            stages.iter().map(|s| {
                (
                    !s.root_srvs.is_empty() || !s.root_uavs.is_empty(),
                    s.root_srvs.as_slice(),
                )
            }),
            scarlett_shader::emit::GUEST_VIEW_MAPPING_SLOT,
        )
    }

    fn new<'a>(
        stages: impl IntoIterator<Item = (bool, &'a [(u8, u32)])>,
        mapping_slot: u8,
    ) -> Self {
        let mut result = Self {
            needs_view_heap: false,
            guest_mapping_params: Vec::new(),
        };
        for (needs, roots) in stages {
            result.needs_view_heap |= needs;
            for &(slot, param) in roots {
                if slot == mapping_slot && !result.guest_mapping_params.contains(&param) {
                    result.guest_mapping_params.push(param);
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn biases_cover_every_guest_root_slot() {
        for n in 0..=255u8 {
            let mask = ViewBiases::from_slots([n, n, 0, 255]);
            for i in 0..=255u8 {
                assert_eq!(mask.contains(i), [n, 0, 255].contains(&i));
            }
        }
    }
    #[test]
    fn mapping_parameters_are_unique_in_stage_order() {
        let a = [(7, 1), (255, 2), (255, 4)];
        let b = [(255, 4), (255, 3), (8, 9)];
        let plan = BindingPlan::new([(true, a.as_slice()), (true, b.as_slice())], 255);
        assert!(plan.needs_view_heap);
        assert_eq!(plan.guest_mapping_params, [2, 4, 3]);
        let plan = BindingPlan::new([(false, &[][..])], 255);
        assert!(!plan.needs_view_heap && plan.guest_mapping_params.is_empty());
    }
}
