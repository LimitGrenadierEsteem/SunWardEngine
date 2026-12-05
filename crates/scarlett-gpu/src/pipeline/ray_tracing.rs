//! Ray tracing off (`SCARLETT_RAY_TRACING=0`, or `SCARLETT_RAYTRACING=0`;
//! off by default, live with `SCARLETT_AB=<s>,SCARLETT_RAY_TRACING_OFF`):
//! the passes that walk the structures (BVH traversal) and that sort rays
//! into bins for them are left out, as the hit resolve and ray activation
//! already are without the structure builder (`make::left_out`). Without
//! the builder the structures hold nothing, so these passes trace no hits.
//! From DexNom/ScarlettPort ab34a8b2 (`pipeline/ray_tracing.rs`), only the
//! traversal and ray-bin classes.

use super::Shader;
use scarlett_shader::{Container, FourCC};
use std::sync::OnceLock;

/// What a pipeline does for ray tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    Traversal,
    RayBins,
    Other,
}

const AB_NAME: &str = "SCARLETT_RAY_TRACING_OFF";

/// Explicit user choice wins over the historical builder switch. No RT is
/// the safe default; the rendering path must not depend on a vendor name.
fn requested_rt(explicit: Option<&str>, old: Option<&str>, builder: Option<&str>) -> bool {
    explicit.or(old).or(builder).is_some_and(|v| v.trim() == "1")
}

fn requested() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let explicit = std::env::var("SCARLETT_RAY_TRACING")
            .or_else(|_| std::env::var("VICTORY_RAY_TRACING")).ok();
        let old = std::env::var("SCARLETT_RAYTRACING")
            .or_else(|_| std::env::var("VICTORY_RAYTRACING")).ok();
        let builder = std::env::var("SCARLETT_BVH_BUILDER")
            .or_else(|_| std::env::var("VICTORY_BVH_BUILDER")).ok();
        let on = requested_rt(explicit.as_deref(), old.as_deref(), builder.as_deref());
        tracing::info!(requested = on, "PC ray tracing policy");
        on
    })
}

// Conservative eligibility for the optional hardware-RT profile. The
// existing arithmetic BVH translator itself does not require DXR. GTX
// drivers may expose tier 1.0, which is not sufficient for this profile.
fn hardware_rt_eligible(ray_tier: i32, shader_model: i32) -> bool {
    ray_tier >= 11 && shader_model >= 0x65
}

fn host_support() -> Option<bool> {
    crate::host::made_host().map(|h| {
        let c = h.capabilities();
        hardware_rt_eligible(c.ray_tier, c.shader_model)
    })
}

pub(super) fn builder_requested() -> bool {
    requested() && host_support() != Some(false)
}

pub(super) fn builder_allowed() -> bool {
    builder_requested() && host_support() == Some(true) && !off_now()
}

/// Whether the switch could be on in this run (asked, or changed by `SCARLETT_AB`).
pub(super) fn may_skip() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit(AB_NAME).is_some() {
        return true;
    }
    !requested() || host_support() != Some(true)
}

/// Whether the passes are left out now. A diagnostic switch is never
/// allowed to override a real missing hardware capability.
pub(super) fn off_now() -> bool {
    if host_support() == Some(false) {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(AB_NAME) {
        return on;
    }
    !requested()
}

/// Why a pipeline of `shaders` is left out while ray tracing is off.
pub(super) fn omission(shaders: &[std::sync::Arc<Shader>]) -> Option<&'static str> {
    if !may_skip() {
        return None;
    }
    shaders
        .iter()
        .find_map(|s| match classify(s.stage, &s.container) {
            Work::Traversal => Some("ray tracing off: BVH traversal"),
            Work::RayBins => Some("ray tracing off: ray bin preparation"),
            Work::Other => None,
        })
}

const RAY_BIN_ENTRIES: [&[u8]; 5] = [
    b"CS_ScreenProbes_EvaluateRayRequests_RayBinning_",
    b"CS_RayBudgeting_Cull_RayBinning_",
    b"CS_ScreenProbes_GenerateRayBins_",
    b"CS_GenerateRayBins_",
    b"CS_GenerateRayBinOffsets_",
];

fn classify(stage: &str, container: &[u8]) -> Work {
    // Never discard a raster pipeline just because one shader contains a
    // BVH opcode. Mixed raster/ray shaders need a separate miss lowering.
    if stage != "compute" { return Work::Other; }
    let Ok(c) = Container::parse(container) else {
        return Work::Other;
    };
    if stage == "compute"
        && c.part(FourCC::PSV0).is_some_and(|psv| {
            psv.data
                .split(|b| *b == 0)
                .any(|entry| RAY_BIN_ENTRIES.iter().any(|name| entry.starts_with(name)))
        })
    {
        return Work::RayBins;
    }
    let Some(programs) = c
        .part(FourCC::DXIL)
        .and_then(|p| scarlett_shader::native_programs(p.data).ok())
    else {
        return Work::Other;
    };
    if programs.iter().any(|p| p.stage == scarlett_shader::HwStage::Cs && traverses(&p.code)) {
        return Work::Traversal;
    }
    Work::Other
}

fn traverses(code: &[u8]) -> bool {
    // The fast scan excludes programs without either MIMG header. Only the
    // decoder can tell a real instruction from a literal or unreachable data.
    code.chunks_exact(4).any(|bytes| {
        let word = u32::from_le_bytes(bytes.try_into().unwrap());
        word >> 26 == 0x3c && (word >> 18) & 0x7e == 0x66 && word & 1 != 0
    }) && scarlett_shader::gfx10::decode(code).is_ok_and(|instructions| {
        instructions.iter().any(|i| {
            matches!(
                i.name(),
                Some("image_bvh_intersect_ray" | "image_bvh64_intersect_ray")
            )
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_is_optional_and_explicit_off_wins() {
        assert!(!requested_rt(None, None, None));
        assert!(requested_rt(None, None, Some("1")));
        assert!(requested_rt(None, Some("1"), None));
        assert!(!requested_rt(Some("0"), Some("1"), Some("1")));
        assert!(requested_rt(Some("1"), Some("0"), Some("0")));
    }

    #[test]
    fn hardware_rt_requires_actual_hardware_capabilities() {
        for tier in [0, 10] {
            assert!(!hardware_rt_eligible(tier, 0x66));
        }
        assert!(!hardware_rt_eligible(11, 0x60));
        assert!(hardware_rt_eligible(11, 0x65));
        assert!(hardware_rt_eligible(11, 0x66));
    }

    #[test]
    fn only_executed_bvh_opcodes_identify_a_traversal_shader() {
        let run = |words: &[u32]| {
            traverses(
                &words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        for header in [0xf198_9f07, 0xf19c_9f07] {
            assert!(run(&[
                header, 0x020d01, 0x05040302, 0x09080706, 0x000c0b0a, 0xbf810000
            ]));
            assert!(!run(&[0xbe98_03ff, header, 0xbf810000])); // scalar literal
            assert!(!run(&[0xbf810000, header])); // unreachable tail
        }
        assert_eq!(classify("compute", b"not a container"), Work::Other);
    }
}
