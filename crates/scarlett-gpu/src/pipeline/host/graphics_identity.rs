//! Canonical in-process identity for the native graphics/mesh factories.
//! Do not hash padding, addresses, or Debug representations.
use super::*;

struct Identity(blake3::Hasher);
impl Identity {
    fn new() -> Self {
        Self(blake3::Hasher::new())
    }
    fn word(&mut self, n: u32) {
        self.0.update(&n.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0.update(&(b.len() as u64).to_le_bytes());
        self.0.update(b);
    }
    fn words(&mut self, w: &[u32]) {
        for &n in w {
            self.word(n);
        }
    }
}

/// All state emitted by host_desc, graphics_depth_bounds_pipeline or
/// mesh_pipeline. The unused stages, stream output, node mask, cached PSO
/// and flags are fixed defaults in these factories.
pub(super) fn graphics_identity(
    g: &GraphicsState,
    root: &[u8],
    shaders: &[&[u8]],
    mesh: bool,
    depth_bounds: bool,
) -> [u8; 32] {
    let mut h = Identity::new();
    h.bytes(b"sunward-native-graphics-v1");
    h.words(&[mesh as u32, depth_bounds as u32, shaders.len() as u32]);
    h.bytes(root);
    for s in shaders {
        h.bytes(s);
    }
    let b = g.made_blend();
    h.words(&[
        b.AlphaToCoverageEnable.0 as u32,
        b.IndependentBlendEnable.0 as u32,
    ]);
    for t in b.RenderTarget {
        h.words(&[
            t.BlendEnable.0 as u32,
            t.LogicOpEnable.0 as u32,
            t.SrcBlend.0 as u32,
            t.DestBlend.0 as u32,
            t.BlendOp.0 as u32,
            t.SrcBlendAlpha.0 as u32,
            t.DestBlendAlpha.0 as u32,
            t.BlendOpAlpha.0 as u32,
            t.LogicOp.0 as u32,
            t.RenderTargetWriteMask as u32,
        ]);
    }
    let r = &g.rasterizer;
    h.words(&[
        g.sample_mask,
        r.FillMode.0 as u32,
        r.CullMode.0 as u32,
        r.FrontCounterClockwise.0 as u32,
        r.DepthBias as u32,
        r.DepthBiasClamp.to_bits(),
        r.SlopeScaledDepthBias.to_bits(),
        r.DepthClipEnable.0 as u32,
        r.MultisampleEnable.0 as u32,
        r.AntialiasedLineEnable.0 as u32,
        r.ForcedSampleCount,
        r.ConservativeRaster.0 as u32,
    ]);
    let d = &g.depth;
    h.words(&[
        d.DepthEnable.0 as u32,
        d.DepthWriteMask.0 as u32,
        d.DepthFunc.0 as u32,
        d.StencilEnable.0 as u32,
        d.StencilReadMask as u32,
        d.StencilWriteMask as u32,
    ]);
    for f in [d.FrontFace, d.BackFace] {
        h.words(&[
            f.StencilFailOp.0 as u32,
            f.StencilDepthFailOp.0 as u32,
            f.StencilPassOp.0 as u32,
            f.StencilFunc.0 as u32,
        ]);
    }
    if !mesh {
        h.word(g.strip_cut.0 as u32);
        let topology = match g.topology.0 {
            19 | 32 => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0,
            _ => g.topology.0,
        };
        h.word(topology as u32);
        h.word(g.inputs.len() as u32);
        // GraphicsState owns the semantic names alongside input elements.
        for (e, n) in g.inputs.iter().zip(&g.names) {
            h.bytes(n.as_bytes());
            h.words(&[
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ]);
        }
    }
    h.word(g.targets.NumRenderTargets);
    for f in g.targets.RTFormats {
        h.word(f.0 as u32);
    }
    h.words(&[g.depth_format.0 as u32, g.samples.Count, g.samples.Quality]);
    *h.0.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(g: &GraphicsState) -> [u8; 32] {
        graphics_identity(g, b"root", &[b"vs", b"ps"], false, false)
    }
    #[test]
    fn native_identity_tracks_state_and_exact_float_bits() {
        let g = GraphicsState::default();
        let k = key(&g);
        let mut v = GraphicsState::default();
        v.sample_mask = 1;
        assert_ne!(k, key(&v));
        let mut v = GraphicsState::default();
        v.rasterizer.DepthBiasClamp = -0.0;
        assert_ne!(k, key(&v));
        let mut v = GraphicsState::default();
        v.depth.StencilReadMask = 2;
        assert_ne!(k, key(&v));
        let mut v = GraphicsState::default();
        v.samples.Quality = 2;
        assert_ne!(k, key(&v));
        let mut v = GraphicsState::default();
        v.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert_ne!(k, key(&v));
        assert_ne!(
            k,
            graphics_identity(&g, b"root", &[b"vs", b"ps"], true, false)
        );
        assert_ne!(
            k,
            graphics_identity(&g, b"root", &[b"vs", b"ps"], false, true)
        );
        assert_ne!(
            k,
            graphics_identity(&g, b"root", &[b"vs", b"ps", b"gs"], false, false)
        );
        assert_ne!(
            k,
            graphics_identity(&g, b"root2", &[b"vs", b"ps"], false, false)
        );
        assert_ne!(
            k,
            graphics_identity(&g, b"root", &[b"v", b"sps"], false, false)
        );
    }
    #[test]
    fn native_identity_normalizes_only_emitted_state() {
        let mut a = GraphicsState::default();
        a.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let mut b = GraphicsState::default();
        b.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(19);
        assert_eq!(key(&a), key(&b));
        a.targets.NumRenderTargets = 1;
        b.targets.NumRenderTargets = 1;
        b.blend.RenderTarget[7].RenderTargetWriteMask = 0;
        assert_eq!(key(&a), key(&b));
        b.blend.RenderTarget[0].RenderTargetWriteMask = 0;
        assert_ne!(key(&a), key(&b));
    }
}
