//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`scarlett_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::sync::Arc;

use scarlett_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
#[cfg(test)]
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

use super::graphics_state::RECTANGLES;
#[cfg(test)]
use super::graphics_state::host_blend;
pub(super) use super::graphics_state::read_blend;
pub(crate) use super::graphics_state::{GraphicsState, Input};

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `SCARLETT_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_ROOT_SRV_DIRECT").is_none())
}

mod binding_plan;
use binding_plan::{BindingPlan, ViewBiases};

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `SCARLETT_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
    view_biases: ViewBiases,
}

impl Stage {
    pub(crate) fn has_view_bias(&self, slot: u8) -> bool {
        self.view_biases.contains(slot)
    }
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) mesh_raster: Option<Box<MeshRasterPipeline>>,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: Arc<RootRecord>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    pub(crate) binding: BindingPlan,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`scarlett_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
}

pub(crate) struct MeshRasterPipeline {
    pub(crate) expansion: HostPipeline,
    pub(crate) layout: scarlett_shader::emit::MeshExpansionLayout,
    pub(crate) uav_param: u32,
    pub(crate) srv_param: u32,
    pub(crate) group_word: Option<(u32, u32)>,
}

/// Why a pipeline gets no host pipeline, and whether that was logged where
/// it was found.
pub(crate) struct Refusal {
    why: String,
    logged: bool,
}

/// A refusal not logged yet: [`HostPipeline::new`] logs it.
fn quiet(why: impl Into<String>) -> Refusal {
    Refusal {
        why: why.into(),
        logged: false,
    }
}

/// A refusal already logged (with the host's error) where it was found.
fn told(why: impl Into<String>) -> Refusal {
    Refusal {
        why: why.into(),
        logged: true,
    }
}

/// The reasons pipelines were refused for, by [`refusal_key`]: each is
/// logged once, and the drop line names it.
static REFUSALS: std::sync::Mutex<Option<std::collections::HashMap<String, String>>> =
    std::sync::Mutex::new(None);

/// One pipeline's key: its shaders and graphics state.
fn refusal_key(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> String {
    format!(
        "{shaders:?} {}",
        g.map(GraphicsState::describe).unwrap_or_default()
    )
}

/// Why the pipeline of `shaders` with `g` was refused, if it was.
pub(crate) fn refusal(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<String> {
    let refusals = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    refusals.as_ref()?.get(&refusal_key(shaders, g)).cloned()
}

/// Notes `r` for the pipeline, and logs it once per pipeline unless it was
/// logged where it was found.
fn note_refusal(r: Refusal, shaders: &[Arc<Shader>], g: Option<&GraphicsState>) {
    let mut refusals = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    let first = refusals
        .get_or_insert_with(Default::default)
        .insert(refusal_key(shaders, g), r.why.clone())
        .is_none();
    if first && !r.logged {
        tracing::warn!(
            ?shaders,
            "no host pipeline: {} (logged once per pipeline)",
            r.why
        );
    }
}

mod graphics_identity;
mod native_factory;
mod stream_factory;
use stream_factory::*;

mod root_cache;
pub(crate) use root_cache::{RootRecord, log_root_cache};
mod root_factory;
mod root_layout;
pub(crate) use root_factory::*;

#[cfg(test)]
mod tests;
