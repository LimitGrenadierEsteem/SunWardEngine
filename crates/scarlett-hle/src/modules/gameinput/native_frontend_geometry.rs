//! Isolated, disabled native-menu geometry prototype for the verified title.
//!
//! This module never changes focus, posts input, or invokes ActionScript. The
//! only guest calls are the title's selectable predicate and native local
//! bounds getter, on the current UI dispatch thread, with no Rust lock held.
//! No pointer in a result may be used as an ownership token on a later frame.
//!
//! World coordinates are GFx stage twips. Mapping host normalized coordinates
//! to that space MUST be established for the actual live root/movie first.
//! There is deliberately no automatic viewport/pixel assumption here.

#![allow(dead_code)]

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Point(pub f32, pub f32);

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Matrix(pub [f32; 8]);

impl Matrix {
    pub(super) const IDENTITY: Self = Self([1., 0., 0., 0., 0., 1., 0., 0.]);

    fn valid(self) -> bool {
        self.0.iter().all(|x| x.is_finite()) && self.0[2] == 0. && self.0[6] == 0.
    }

    pub(super) fn transform(self, p: Point) -> Option<Point> {
        if !self.valid() || !p.0.is_finite() || !p.1.is_finite() {
            return None;
        }
        let x = self.0[0] as f64 * p.0 as f64 + self.0[1] as f64 * p.1 as f64 + self.0[3] as f64;
        let y = self.0[4] as f64 * p.0 as f64 + self.0[5] as f64 * p.1 as f64 + self.0[7] as f64;
        let result = Point(x as f32, y as f32);
        (result.0.is_finite() && result.1.is_finite()).then_some(result)
    }

    /// The same parent-times-local order as native 511e990.
    pub(super) fn compose(self, local: Self) -> Option<Self> {
        if !self.valid() || !local.valid() {
            return None;
        }
        let p = self.0.map(f64::from);
        let l = local.0.map(f64::from);
        let result = Self([
            (p[0] * l[0] + p[1] * l[4]) as f32,
            (p[0] * l[1] + p[1] * l[5]) as f32,
            0.,
            (p[0] * l[3] + p[1] * l[7] + p[3]) as f32,
            (p[4] * l[0] + p[5] * l[4]) as f32,
            (p[4] * l[1] + p[5] * l[5]) as f32,
            0.,
            (p[4] * l[3] + p[5] * l[7] + p[7]) as f32,
        ]);
        result.valid().then_some(result)
    }

    /// Reject numerically singular transforms instead of expanding a hit box.
    pub(super) fn inverse_point(self, p: Point) -> Option<Point> {
        if !self.valid() || !p.0.is_finite() || !p.1.is_finite() {
            return None;
        }
        let m = self.0.map(f64::from);
        let det = m[0] * m[5] - m[1] * m[4];
        let scale = m[0].abs().max(m[1].abs()).max(m[4].abs()).max(m[5].abs());
        if scale == 0. || det.abs() <= scale * scale * 1e-10 {
            return None;
        }
        let x = p.0 as f64 - m[3];
        let y = p.1 as f64 - m[7];
        let result = Point(
            ((m[5] * x - m[1] * y) / det) as f32,
            ((m[0] * y - m[4] * x) / det) as f32,
        );
        (result.0.is_finite() && result.1.is_finite()).then_some(result)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Rect(pub [f32; 4]);

impl Rect {
    fn valid(self) -> bool {
        self.0.iter().all(|x| x.is_finite()) && self.0[0] < self.0[2] && self.0[1] < self.0[3]
    }

    pub(super) fn contains(self, p: Point) -> bool {
        self.valid()
            && p.0.is_finite()
            && p.1.is_finite()
            && p.0 >= self.0[0]
            && p.0 < self.0[2]
            && p.1 >= self.0[1]
            && p.1 < self.0[3]
    }

    fn translated(self, offset: Point) -> Option<Self> {
        let r = Self([
            self.0[0] + offset.0,
            self.0[1] + offset.1,
            self.0[2] + offset.0,
            self.0[3] + offset.1,
        ]);
        r.valid().then_some(r)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Clip {
    pub(super) world: Matrix,
    pub(super) local_rect: Rect,
}
impl Clip {
    fn contains(self, point: Point) -> bool {
        self.world
            .inverse_point(point)
            .is_some_and(|p| self.local_rect.contains(p))
    }
}

/// A point carries the exact native stage-root identity for which its mapping
/// was established. A point from another movie must never hit this movie.
#[derive(Clone, Copy, Debug)]
pub(super) struct StagePoint {
    pub(super) root_view: usize,
    pub(super) native_stage_root: usize,
    pub(super) twips: Point,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StageMapping {
    root_view: usize,
    native_stage_root: usize,
    normalized_to_twips: Matrix,
}
impl StageMapping {
    /// # Safety
    /// Caller has proved this matrix against this live native root/movie's
    /// actual viewport and stage transform, including letterboxing. Merely
    /// observing a window size or a 20-twips-per-pixel constant is insufficient.
    pub(super) unsafe fn from_verified_alignment(
        root_view: usize,
        native_stage_root: usize,
        normalized_to_twips: Matrix,
    ) -> Option<Self> {
        if root_view < 0x10000
            || native_stage_root < 0x10000
            || normalized_to_twips.inverse_point(Point(0., 0.)).is_none()
        {
            return None;
        }
        Some(Self {
            root_view,
            native_stage_root,
            normalized_to_twips,
        })
    }

    pub(super) fn map_point(self, normalized: Point) -> Option<StagePoint> {
        if !(0. ..=1.).contains(&normalized.0) || !(0. ..=1.).contains(&normalized.1) {
            return None;
        }
        Some(StagePoint {
            root_view: self.root_view,
            native_stage_root: self.native_stage_root,
            twips: self.normalized_to_twips.transform(normalized)?,
        })
    }
}

#[derive(Debug)]
pub(super) struct Piece {
    pub(super) native: usize,
    pub(super) native_stage_root: usize,
    pub(super) local_bounds: Rect,
    pub(super) world: Matrix,
    pub(super) clips: Vec<Clip>,
}
impl Piece {
    fn hit(&self, point: StagePoint) -> bool {
        point.native_stage_root == self.native_stage_root
            && self
                .world
                .inverse_point(point.twips)
                .is_some_and(|p| self.local_bounds.contains(p))
            && self.clips.iter().all(|clip| clip.contains(point.twips))
    }
}

#[derive(Debug)]
pub(super) struct VerifiedGeometry {
    pub(super) view: usize,
    pub(super) root_view: usize,
    pub(super) pieces: Vec<Piece>,
    // !Send/!Sync: all borrowed native identity is limited to this dispatch.
    _dispatch_only: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl VerifiedGeometry {
    pub(super) fn hit_test(&self, point: StagePoint) -> bool {
        self.root_view == point.root_view && self.pieces.iter().any(|piece| piece.hit(point))
    }
}

/// Render nodes occupy 0x48-byte slots after a 0x30-byte page header. This is
/// the bounded form of 503e110's modular divide-by-nine arithmetic.
fn render_slot(node: usize) -> Option<(usize, usize)> {
    let offset = (node & 0xfff).checked_sub(0x30)?;
    if offset % 0x48 != 0 || offset / 0x48 >= 56 {
        return None;
    }
    Some((node & !0xfff, offset / 0x48))
}

/// Live-proven full row path: native actual world and native cached rendered
/// origin must describe the same unrotated, unscaled rectangle. No menu sizes,
/// positions, row count, or labels are encoded by this calculation.
fn full_row_bounds(origin: Point, size: Point, world: Matrix) -> Option<Rect> {
    if !origin.0.is_finite()
        || !origin.1.is_finite()
        || !size.0.is_finite()
        || !size.1.is_finite()
        || size.0 <= 0.
        || size.1 <= 0.
        || !world.valid()
        || world.0[0] != 1.
        || world.0[1] != 0.
        || world.0[4] != 0.
        || world.0[5] != 1.
        || (world.0[3] - origin.0 * 20.).abs() > 0.05
        || (world.0[7] - origin.1 * 20.).abs() > 0.05
    {
        return None;
    }
    let rect = Rect([0., 0., size.0 * 20., size.1 * 20.]);
    rect.valid().then_some(rect)
}

#[cfg(windows)]
mod native {
    use super::*;
    use std::{ffi::c_void, marker::PhantomData};
    const ROOT_VIEW: usize = 0x6310bd0;
    const VIEW_TABLES: [usize; 13] = [
        ROOT_VIEW, 0x631c2d0, 0x631c680, 0x63141d0, 0x63149a0, 0x6317ad0, 0x63127c0, 0x6310470,
        0x63100a0, 0x6312440, 0x631ad00, 0x61a1ac0, 0x619f590,
    ];
    const SPRITES: [(usize, usize); 4] = [
        (0x6635100, 0x45b9d40),
        (0x663d2d0, 0x45b9d40),
        (0x663da30, 0x45b9d40),
        (0x6637080, 0x511ea20),
    ];
    const EMPTY: [usize; 5] = [0x61ac550, 0x6635500, 0x66357b0, 0x6636050, 0x663f010];
    const MAX_PARENTS: usize = 32;
    const MAX_BOUNDS_NODES: usize = 256;
    const MAX_VIEW_NODES: usize = 64;
    const MAX_PIECES: usize = 16;
    const CODE: [(usize, usize, u64); 22] = [
        (0x45b2c80, 0x93, 0x750d88a5cef4e21a),
        (0x511e950, 0x33, 0xb6a622e10166c713),
        (0x511e990, 0x8e, 0xbc4d6ea89e3fbbed),
        (0x5159620, 0x29, 0x487e32d23983524f),
        (0x503e110, 0x28, 0x6cd61723341718e4),
        (0x503e100, 8, 0xb0b5420d2eeb672b),
        (0x4e3bfa0, 5, 0x86045411bfbb31dc),
        (0x45b9d40, 0x1d, 0xa1724a27b00a3db6),
        (0x511ea20, 0x193, 0x2af3d0efe3379e4a),
        (0x511e760, 0x1bc, 0xec51b003af7c5567),
        (0x511e920, 0xc, 0xec564522baeccbff),
        (0x511ebc0, 0x119, 0x197eda0fddf0f307),
        (0xc80b90, 0x34, 0xd8571d499e3f01ee),
        (0x623c20, 0x127, 0xd0033d7b5f6765a0),
        (0x45b2440, 0x2e8, 0x85f756974125afc4),
        (0x22da840, 0x4e, 0x9e626553937e6c0c),
        (0x4f21cc0, 0x32, 0x3fc91df8cf03a085),
        (0x4f21d10, 0x10, 0x7d79107b42e8dd25),
        (0x4f21d20, 0x3c, 0x0413f613f79884c6),
        (0x591010, 0xc3, 0xa6d7c8eb6c47533c),
        (0x591260, 0x51, 0xf2f27bb128689360),
        (0x59d050, 9, 0x992bae674014a982),
    ];
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetLastError() -> u32;
        fn SetLastError(error: u32);
        fn ReadProcessMemory(
            process: isize,
            address: *const c_void,
            buffer: *mut c_void,
            size: usize,
            read: *mut usize,
        ) -> i32;
    }
    struct LastError(u32);
    impl LastError {
        fn save() -> Self {
            Self(unsafe { GetLastError() })
        }
    }
    impl Drop for LastError {
        fn drop(&mut self) {
            unsafe { SetLastError(self.0) }
        }
    }

    fn read_bytes(address: usize, size: usize) -> Option<Vec<u8>> {
        if address < 0x10000 || address.checked_add(size)? > 0x0000_8000_0000_0000 || size > 8192 {
            return None;
        }
        let mut result = vec![0; size];
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as _,
                result.as_mut_ptr().cast(),
                size,
                &mut count,
            )
        };
        (ok != 0 && count == size).then_some(result)
    }
    fn word(b: &[u8], o: usize) -> Option<usize> {
        Some(usize::from_le_bytes(
            b.get(o..o.checked_add(8)?)?.try_into().ok()?,
        ))
    }
    fn u32_at(b: &[u8], o: usize) -> Option<u32> {
        Some(u32::from_le_bytes(
            b.get(o..o.checked_add(4)?)?.try_into().ok()?,
        ))
    }
    fn float(b: &[u8], o: usize) -> Option<f32> {
        Some(f32::from_bits(u32_at(b, o)?))
    }
    fn pair(b: &[u8], o: usize) -> Option<Point> {
        Some(Point(float(b, o)?, float(b, o + 4)?))
    }
    fn unit_layout(b: &[u8]) -> bool {
        pair(b, 0x108) == Some(Point(1., 1.))
            && pair(b, 0x110) == Some(Point(1., 1.))
            && float(b, 0x128) == Some(0.)
    }
    fn ptr(a: usize) -> Option<usize> {
        word(&read_bytes(a, 8)?, 0)
    }
    fn matrix(a: usize) -> Option<Matrix> {
        let b = read_bytes(a, 32)?;
        let mut m = [0.; 8];
        for (i, v) in m.iter_mut().enumerate() {
            *v = f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().ok()?);
        }
        let m = Matrix(m);
        m.valid().then_some(m)
    }
    fn fnv(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf29ce484222325, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        })
    }

    #[derive(Clone, Copy)]
    struct Image {
        base: usize,
        size: usize,
    }
    impl Image {
        fn at(self, rva: usize, n: usize) -> Option<usize> {
            (rva.checked_add(n)? <= self.size)
                .then(|| self.base.checked_add(rva))
                .flatten()
        }
        fn rva(self, p: usize) -> Option<usize> {
            let r = p.checked_sub(self.base)?;
            (r < self.size).then_some(r)
        }
        fn slot(self, table: usize, offset: usize, expected: usize) -> bool {
            self.at(table + offset, 8).and_then(ptr) == self.at(expected, 1)
        }
    }
    type Selectable = unsafe extern "win64" fn(usize) -> u8;
    type Bounds = unsafe extern "win64" fn(usize, *mut Rect, *const Matrix) -> *mut Rect;
    type ViewportDimensions = unsafe extern "win64" fn(usize, *mut [f32; 2]);

    pub(crate) struct GeometryApi {
        image: Image,
    }
    impl GeometryApi {
        /// Validates immutable code and relevant vtable slots. No patches.
        pub(crate) fn new(base: usize, size: usize) -> Option<Self> {
            let _error = LastError::save();
            let image = Image { base, size };
            if size != 0xb06d000 || read_bytes(base, 2)?.as_slice() != b"MZ" {
                return None;
            }
            for (r, n, h) in CODE {
                if fnv(&read_bytes(image.at(r, n)?, n)?) != h {
                    return None;
                }
            }
            for (t, b) in SPRITES {
                if !image.slot(t, 0x18, 0x511e930)
                    || !image.slot(t, 0x1e0, 0x59d050)
                    || !image.slot(t, 0x1f0, 0x45b2c70)
                    || !image.slot(t, 0x1f8, b)
                {
                    return None;
                }
            }
            if !image.slot(ROOT_VIEW, 0x1b0, 0x76bfb0) {
                return None;
            }
            Some(Self { image })
        }

        /// # Safety
        /// Must run synchronously within the owning title UI dispatch, after
        /// its normal map processing, with native object lifetime/route proven
        /// by the caller. No Rust mutex may be held. No guest pointer is retained
        /// between callbacks. This query can refresh native graphics caches.
        pub(crate) unsafe fn geometry_for_view(
            &self,
            view: usize,
            root: usize,
        ) -> Option<VerifiedGeometry> {
            let _error = LastError::save();
            let path = self.view_path(view, root)?;
            let selectable: Selectable =
                unsafe { std::mem::transmute(self.image.at(0xc80b90, 1)?) };
            if unsafe { selectable(view) } == 0 {
                return None;
            }
            if !self.view_path_stable(&path) {
                return None;
            }
            if let Some(piece) = self.full_row_piece(&path) {
                if !self.view_path_stable(&path) {
                    return None;
                }
                return Some(VerifiedGeometry {
                    view,
                    root_view: root,
                    pieces: vec![piece],
                    _dispatch_only: PhantomData,
                });
            }
            let mut pieces = Vec::new();
            let mut seen = Vec::new();
            unsafe { self.collect_view_artwork(view, root, 0, &mut seen, &mut pieces) }?;
            if pieces.is_empty() || !self.view_path_stable(&path) {
                return None;
            }
            Some(VerifiedGeometry {
                view,
                root_view: root,
                pieces,
                _dispatch_only: PhantomData,
            })
        }

        /// # Safety
        /// Same current-dispatch lifetime/no-lock contract as geometry_for_view.
        /// This calls the native viewport getter, with the proven fallback
        /// pointer at999abb0 when the exact root's optional+1f0 is null.
        pub(crate) unsafe fn map_point(
            &self,
            view: usize,
            root: usize,
            normalized: Point,
        ) -> Option<StagePoint> {
            let _error = LastError::save();
            let path = self.view_path(view, root)?;
            if path.iter().any(|(_, b)| !unit_layout(b)) {
                return None;
            }
            let rb = read_bytes(root, 0x208)?;
            if self.image.rva(word(&rb, 0)?) != Some(ROOT_VIEW) || word(&rb, 0x70)? != 0 {
                return None;
            }
            let optional = word(&rb, 0x1f0)?;
            let viewport = if optional != 0 {
                optional
            } else {
                ptr(self.image.at(0x999abb0, 8)?)?
            };
            let vt = ptr(viewport)?;
            let vt_rva = self.image.rva(vt)?;
            let method = ptr(self.image.at(vt_rva + 0x30, 8)?)?;
            self.image.rva(method)?;
            let get: ViewportDimensions =
                unsafe { std::mem::transmute(self.image.at(0x22da840, 1)?) };
            let mut dims = [0.; 2];
            unsafe { get(view, &mut dims) };
            let size = Point(dims[0], dims[1]);
            if dims
                .iter()
                .any(|v| !v.is_finite() || *v <= 0. || *v > 65536.)
                || pair(&rb, 0xb0) != Some(size)
                || pair(&rb, 0x118) != Some(size)
                || pair(&rb, 0x120) != Some(Point(0., 0.))
            {
                return None;
            }
            // A current full-viewport ancestor anchors this native stage to
            // the root layout. A different root/movie or transformed viewport
            // cannot inherit the mapping from a previously inspected screen.
            let mut stage = None;
            for (_, b) in &path {
                if pair(b, 0x118) != Some(size) || pair(b, 0x120) != Some(Point(0., 0.)) {
                    continue;
                }
                let Some(native) = self.native_from_view(b)? else {
                    continue;
                };
                let chain = self.native_chain(native)?;
                if chain.iter().any(|s| s.clip.is_some()) {
                    return None;
                }
                let (world, _) = Self::world_and_clips(&chain)?;
                if world != Matrix::IDENTITY {
                    return None;
                }
                if chain
                    .iter()
                    .any(|s| self.native_snapshot(s.address).as_ref() != Some(s))
                {
                    return None;
                }
                stage = Some(chain.last()?.address);
                break;
            }
            let current = read_bytes(root, 0x208)?;
            let current_viewport = if word(&current, 0x1f0)? != 0 {
                word(&current, 0x1f0)?
            } else {
                ptr(self.image.at(0x999abb0, 8)?)?
            };
            if current_viewport != viewport
                || ptr(viewport) != Some(vt)
                || ptr(vt + 0x30) != Some(method)
                || current[0x118..0x130] != rb[0x118..0x130]
                || !self.view_path_stable(&path)
            {
                return None;
            }
            let mapping = unsafe {
                StageMapping::from_verified_alignment(
                    root,
                    stage?,
                    Matrix([size.0 * 20., 0., 0., 0., 0., size.1 * 20., 0., 0.]),
                )
            }?;
            mapping.map_point(normalized)
        }

        fn full_row_piece(&self, path: &[(usize, Vec<u8>)]) -> Option<Piece> {
            let (view, b) = path.first()?;
            let (_, parent) = path.get(1)?;
            if self.image.rva(word(b, 0)?) != Some(0x6310470)
                || self.image.rva(word(parent, 0)?) != Some(0x631ad00)
                || path.iter().any(|(_, h)| !unit_layout(h))
            {
                return None;
            }
            let native = self.native_from_view(b)??;
            let chain = self.native_chain(native)?;
            let (world, clips) = Self::world_and_clips(&chain)?;
            let rect = full_row_bounds(pair(b, 0x120)?, pair(b, 0x118)?, world)?;
            // Cached rendered geometry must agree with the native row's current
            // declared size under the verified unit-scale layout path.
            if pair(b, 0xb0) != pair(b, 0x118) {
                return None;
            }
            if chain
                .iter()
                .any(|s| self.native_snapshot(s.address).as_ref() != Some(s))
                || self.native_from_view(&self.view_header(*view)?) != Some(Some(native))
            {
                return None;
            }
            Some(Piece {
                native,
                native_stage_root: chain.last()?.address,
                local_bounds: rect,
                world,
                clips,
            })
        }

        fn world_and_clips(chain: &[NativeSnapshot]) -> Option<(Matrix, Vec<Clip>)> {
            let mut world = Matrix::IDENTITY;
            let mut clips = Vec::new();
            for s in chain.iter().rev() {
                world = world.compose(s.local)?;
                if let Some(rect) = s.clip {
                    clips.push(Clip {
                        world,
                        local_rect: rect,
                    });
                }
            }
            Some((world, clips))
        }

        /// Returns a concrete hit only; blank space never becomes a selection.
        pub(crate) unsafe fn hit_test_view(
            &self,
            view: usize,
            root: usize,
            point: StagePoint,
        ) -> Option<VerifiedGeometry> {
            let g = unsafe { self.geometry_for_view(view, root) }?;
            g.hit_test(point).then_some(g)
        }

        fn view_header(&self, view: usize) -> Option<Vec<u8>> {
            let b = read_bytes(view, 0x178)?;
            let t = self.image.rva(word(&b, 0)?)?;
            if !VIEW_TABLES.contains(&t) {
                return None;
            }
            Some(b)
        }
        fn view_path(&self, view: usize, root: usize) -> Option<Vec<(usize, Vec<u8>)>> {
            let mut out = Vec::new();
            let mut at = view;
            for _ in 0..MAX_PARENTS {
                if out.iter().any(|(a, _)| *a == at) {
                    return None;
                }
                let b = self.view_header(at)?;
                let parent = word(&b, 0x70)?;
                if u32_at(&b, 0x148)? & 0xc00 != 0 {
                    return None;
                }
                if at == view && (b[0x153] != 1 || b[0x155] != 1) {
                    return None;
                }
                let is_root = self.image.rva(word(&b, 0)?) == Some(ROOT_VIEW);
                out.push((at, b));
                if at == root {
                    return (parent == 0 && is_root).then_some(out);
                }
                if parent == 0 || is_root {
                    return None;
                }
                at = parent;
            }
            None
        }
        fn view_path_stable(&self, path: &[(usize, Vec<u8>)]) -> bool {
            path.iter().all(|(p, b)| {
                self.view_header(*p).is_some_and(|n| {
                    word(&n, 0) == word(b, 0)
                        && word(&n, 0x70) == word(b, 0x70)
                        && n[0xa0..0x130] == b[0xa0..0x130]
                        && n[0x148..0x156] == b[0x148..0x156]
                })
            })
        }

        unsafe fn collect_view_artwork(
            &self,
            view: usize,
            root: usize,
            depth: usize,
            seen: &mut Vec<usize>,
            out: &mut Vec<Piece>,
        ) -> Option<()> {
            if depth >= 16 || seen.len() >= MAX_VIEW_NODES || seen.contains(&view) {
                return None;
            }
            seen.push(view);
            let b = self.view_header(view)?;
            // A positively identified hidden branch is safely absent. An
            // unreadable or unsupported type still rejects the whole query.
            if u32_at(&b, 0x148)? & 0xc00 != 0 {
                return Some(());
            }
            self.view_path(view, root)?;
            if let Some(native) = self.native_from_view(&b)? {
                let piece = unsafe { self.piece(native) }?;
                let current = self.view_header(view)?;
                if self.native_from_view(&current) != Some(Some(native))
                    || word(&current, 0x70) != word(&b, 0x70)
                {
                    return None;
                }
                if let Some(piece) = piece {
                    if out.len() >= MAX_PIECES {
                        return None;
                    }
                    out.push(piece);
                    return Some(());
                }
            }
            // Missing row artwork is handled by verified child-view artwork,
            // never by cached +120 or guessed local/screen rectangles.
            let count = u32_at(&b, 0x16c)? as i32;
            if count < 0 || count as usize > MAX_VIEW_NODES - seen.len() {
                return None;
            }
            if count == 0 {
                return Some(());
            }
            let array = word(&b, 0x170)?;
            let children = read_bytes(array, (count as usize).checked_mul(8)?)?;
            for i in 0..count as usize {
                let child = word(&children, i * 8)?;
                if child == 0 {
                    return None;
                }
                let cb = self.view_header(child)?;
                if word(&cb, 0x70)? != view {
                    return None;
                }
                unsafe { self.collect_view_artwork(child, root, depth + 1, seen, out) }?;
            }
            let current = self.view_header(view)?;
            (word(&current, 0) == word(&b, 0)
                && word(&current, 0x170) == Some(array)
                && u32_at(&current, 0x16c) == Some(count as u32))
            .then_some(())
        }
        fn native_from_view(&self, b: &[u8]) -> Option<Option<usize>> {
            let resource = word(b, 0xd0)?;
            if resource == 0 {
                return Some(None);
            }
            let wrapper = ptr(resource.checked_add(0x30)?)?;
            let w = read_bytes(wrapper, 0x38)?;
            if self.image.rva(word(&w, 0)?) != Some(0x61b1ce0) || u32_at(&w, 0x28)? & 0x8f != 10 {
                return None;
            }
            let object = word(&w, 0x30)?;
            let traits = ptr(object.checked_add(0x28)?)?;
            let t = read_bytes(traits, 0x94)?;
            if t[0x88] & 0x20 != 0 || !(0x18..=0x23).contains(&u32_at(&t, 0x90)?) {
                return None;
            }
            Some(Some(ptr(object.checked_add(0x88)?)?))
        }

        fn node_data(&self, node: usize) -> Option<usize> {
            let (page, index) = render_slot(node)?;
            let data = ptr(page.checked_add(0x20)?)?;
            ptr(data.checked_add(0x28 + index * 8)?)
        }
        fn native_snapshot(&self, native: usize) -> Option<NativeSnapshot> {
            let b = read_bytes(native, 0x88)?;
            let table = self.image.rva(word(&b, 0)?)?;
            // AS3 visible getter169d230 ->169d2b0 ->native virtual+1e0
            // ->59d050 reads precisely this flag, including for stage parents.
            if b[0x6b] & 0x40 == 0 {
                return None;
            }
            let bounds = if let Some((_, f)) = SPRITES.iter().find(|(t, _)| *t == table) {
                *f
            } else if table == 0x663cdd0 {
                0x511ebc0
            } else if EMPTY.contains(&table) {
                0x511e920
            } else {
                return None;
            };
            if !self.image.slot(table, 0x1f8, bounds) {
                return None;
            }
            let getter = ptr(self.image.at(table + 0x18, 8)?)?;
            if ![self.image.at(0x511e930, 1)?, self.image.at(0x511e950, 1)?].contains(&getter) {
                return None;
            }
            // Reject explicit masks and mask-character depth flags. Unknown
            // complex clipping is not approximated by an axis-aligned box.
            if word(&b, 0x78)? != 0
                || u16::from_le_bytes(b[0x6a..0x6c].try_into().ok()?) & 0x8000 != 0
            {
                return None;
            }
            let node = word(&b, 0x48)?;
            let cache = word(&b, 0x60)?;
            let node_data = if node != 0 {
                Some(self.node_data(node)?)
            } else {
                None
            };
            if let Some(data) = node_data {
                if read_bytes(data, 0xc)?[0xb] & 2 != 0 {
                    return None;
                }
            }
            let local = if cache != 0 {
                matrix(cache)?
            } else if let Some(data) = node_data {
                matrix(data + 0x10)?
            } else {
                Matrix::IDENTITY
            };
            let scroll = word(&b, 0x80)?;
            let clip = if scroll == 0 {
                None
            } else {
                let sb = read_bytes(scroll, 0x61)?;
                if sb[0x60] != 0 {
                    return None;
                }
                let mut f = [0.; 4];
                for (i, x) in f.iter_mut().enumerate() {
                    *x = f64::from_le_bytes(sb[i * 8..i * 8 + 8].try_into().ok()?) as f32;
                }
                let rect = Rect(f);
                if !rect.valid() {
                    return None;
                }
                Some(rect)
            };
            Some(NativeSnapshot {
                address: native,
                table,
                parent: word(&b, 0x38)?,
                node,
                cache,
                scroll,
                local,
                clip,
                bounds,
            })
        }
        fn native_chain(&self, native: usize) -> Option<Vec<NativeSnapshot>> {
            let mut chain = Vec::new();
            let mut at = native;
            for _ in 0..MAX_PARENTS {
                if chain.iter().any(|s: &NativeSnapshot| s.address == at) {
                    return None;
                }
                let s = self.native_snapshot(at)?;
                at = s.parent;
                chain.push(s);
                if at == 0 {
                    return Some(chain);
                }
            }
            None
        }

        fn preflight_bounds(
            &self,
            native: usize,
            parent: Option<usize>,
            depth: usize,
            seen: &mut Vec<NativeSnapshot>,
            target: usize,
        ) -> Option<()> {
            if depth >= 16
                || seen.len() >= MAX_BOUNDS_NODES
                || seen.iter().any(|x| x.address == native)
            {
                return None;
            }
            let s = self.native_snapshot(native)?;
            if parent.is_some_and(|p| s.parent != p) || native != target && s.scroll != 0 {
                return None;
            }
            seen.push(s.clone());
            if SPRITES.iter().any(|(t, _)| *t == s.table) {
                let b = read_bytes(native + 0xd8, 16)?;
                let array = word(&b, 0)?;
                let count = word(&b, 8)?;
                if count > MAX_BOUNDS_NODES - seen.len() {
                    return None;
                }
                if count != 0 {
                    let entries = read_bytes(array, count.checked_mul(16)?)?;
                    for i in 0..count {
                        let child = word(&entries, i * 16)?;
                        if child != 0 {
                            self.preflight_bounds(child, Some(native), depth + 1, seen, target)?;
                        }
                    }
                }
            } else if s.table == 0x663cdd0 {
                // Definition-path bounds performs two additional virtuals.
                // Dynamic graphics use the title's existing native getter.
                if ptr(native + 0xd0)? == 0 {
                    if !self.image.slot(s.table, 0x90, 0x511ece0) {
                        return None;
                    }
                    let definition = ptr(native + 0xc8)?;
                    let vt = ptr(definition)?;
                    if ptr(vt.checked_add(0x38)?) != self.image.at(0x511ed30, 1) {
                        return None;
                    }
                }
            }
            Some(())
        }

        unsafe fn piece(&self, native: usize) -> Option<Option<Piece>> {
            let chain = self.native_chain(native)?;
            let target = &chain[0];
            if !SPRITES.iter().any(|(t, _)| *t == target.table) {
                return None;
            }
            let mut seen = Vec::new();
            self.preflight_bounds(native, None, 0, &mut seen, native)?;
            let mut world = Matrix::IDENTITY;
            let mut clips = Vec::new();
            for s in chain.iter().rev() {
                world = world.compose(s.local)?;
                if let Some(rect) = s.clip {
                    clips.push(Clip {
                        world,
                        local_rect: rect,
                    });
                }
            }
            // Native getter with identity returns local bounds. The AS3 Sprite
            // implementation subtracts its own ScrollRect origin; restore that
            // origin because the actual world already includes T(-origin).
            let call: Bounds = unsafe { std::mem::transmute(self.image.at(target.bounds, 1)?) };
            let mut rect = Rect([0.; 4]);
            let output = &mut rect as *mut Rect;
            if unsafe { call(native, output, &Matrix::IDENTITY) } != output {
                return None;
            }
            if !rect.0.iter().all(|v| v.is_finite()) {
                return None;
            }
            if !rect.valid() {
                return Some(None);
            }
            if target.bounds == 0x511ea20 {
                if let Some(c) = target.clip {
                    rect = rect.translated(Point(c.0[0], c.0[1]))?;
                }
            }
            if chain
                .iter()
                .chain(&seen)
                .any(|s| self.native_snapshot(s.address).as_ref() != Some(s))
            {
                return None;
            }
            Some(Some(Piece {
                native,
                native_stage_root: chain.last()?.address,
                local_bounds: rect,
                world,
                clips,
            }))
        }
    }
    #[derive(Clone, Debug, PartialEq)]
    struct NativeSnapshot {
        address: usize,
        table: usize,
        parent: usize,
        node: usize,
        cache: usize,
        scroll: usize,
        local: Matrix,
        clip: Option<Rect>,
        bounds: usize,
    }
}

#[cfg(windows)]
pub(super) use native::GeometryApi;

#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: Point, b: Point) {
        assert!(
            (a.0 - b.0).abs() < 0.001 && (a.1 - b.1).abs() < 0.001,
            "{a:?} {b:?}"
        );
    }
    #[test]
    fn affine_inverse_preserves_rotated_scaled_point() {
        let m = Matrix([0., -3., 0., 100., 2., 0., 0., 200.]);
        let p = Point(8., 12.);
        near(m.inverse_point(m.transform(p).unwrap()).unwrap(), p);
    }
    #[test]
    fn parent_local_order_matches_native() {
        let parent = Matrix([2., 0., 0., 100., 0., 3., 0., 200.]);
        let local = Matrix([0., -1., 0., 5., 1., 0., 0., 7.]);
        let p = Point(3., 4.);
        near(
            parent.compose(local).unwrap().transform(p).unwrap(),
            parent.transform(local.transform(p).unwrap()).unwrap(),
        );
    }
    #[test]
    fn reflection_is_supported_without_inverted_rect() {
        let m = Matrix([-2., 0., 0., 50., 0., 1., 0., 0.]);
        near(m.inverse_point(Point(30., 5.)).unwrap(), Point(10., 5.));
    }
    #[test]
    fn singular_nan_and_non_affine_transforms_decline() {
        for m in [
            Matrix([1., 2., 0., 0., 2., 4., 0., 0.]),
            Matrix([f32::NAN, 0., 0., 0., 0., 1., 0., 0.]),
            Matrix([1., 0., 1., 0., 0., 1., 0., 0.]),
        ] {
            assert!(m.inverse_point(Point(0., 0.)).is_none());
        }
    }
    #[test]
    fn rotated_clip_uses_inverse_not_world_aabb() {
        let m = Matrix([1., -1., 0., 0., 1., 1., 0., 0.]);
        let clip = Clip {
            world: m,
            local_rect: Rect([0., 0., 10., 10.]),
        };
        assert!(clip.contains(Point(0., 10.)));
        assert!(!clip.contains(Point(9., 1.)));
    }
    #[test]
    fn scroll_origin_is_applied_once() {
        let original = Matrix([2., 0., 0., 100., 0., 3., 0., 200.]);
        let scroll = Rect([10., 20., 30., 40.]);
        let actual = original
            .compose(Matrix([1., 0., 0., -10., 0., 1., 0., -20.]))
            .unwrap();
        let clip = Clip {
            world: actual,
            local_rect: scroll,
        };
        assert!(clip.contains(Point(100., 200.)));
        assert!(clip.contains(Point(139., 259.)));
        assert!(!clip.contains(Point(140., 260.)));
        let returned_native_bounds = Rect([0., 0., 20., 20.]);
        let content_bounds = returned_native_bounds.translated(Point(10., 20.)).unwrap();
        assert!(content_bounds.contains(actual.inverse_point(Point(101., 201.)).unwrap()));
    }
    #[test]
    fn all_ancestor_clips_must_contain_point() {
        let p = Piece {
            native: 1,
            native_stage_root: 2,
            local_bounds: Rect([0., 0., 100., 100.]),
            world: Matrix::IDENTITY,
            clips: vec![
                Clip {
                    world: Matrix::IDENTITY,
                    local_rect: Rect([0., 0., 80., 80.]),
                },
                Clip {
                    world: Matrix::IDENTITY,
                    local_rect: Rect([20., 20., 60., 60.]),
                },
            ],
        };
        assert!(p.hit(StagePoint {
            root_view: 3,
            native_stage_root: 2,
            twips: Point(30., 30.)
        }));
        assert!(!p.hit(StagePoint {
            root_view: 3,
            native_stage_root: 2,
            twips: Point(10., 10.)
        }));
    }
    #[test]
    fn blank_space_and_foreign_stage_never_hit() {
        let g = VerifiedGeometry {
            view: 1,
            root_view: 2,
            pieces: vec![Piece {
                native: 3,
                native_stage_root: 4,
                local_bounds: Rect([0., 0., 10., 10.]),
                world: Matrix::IDENTITY,
                clips: vec![],
            }],
            _dispatch_only: std::marker::PhantomData,
        };
        assert!(!g.hit_test(StagePoint {
            root_view: 2,
            native_stage_root: 4,
            twips: Point(50., 50.)
        }));
        assert!(!g.hit_test(StagePoint {
            root_view: 2,
            native_stage_root: 5,
            twips: Point(5., 5.)
        }));
        assert!(!g.hit_test(StagePoint {
            root_view: 6,
            native_stage_root: 4,
            twips: Point(5., 5.)
        }));
    }
    #[test]
    fn half_open_edges_do_not_select_two_neighbors() {
        assert!(!Rect([0., 0., 10., 10.]).contains(Point(10., 5.)));
        assert!(Rect([10., 0., 20., 10.]).contains(Point(10., 5.)));
        assert!(!Rect([10., 0., 20., 10.]).contains(Point(f32::NAN, 5.)));
    }
    #[test]
    fn render_slot_bounds_match_native_page_layout() {
        assert_eq!(render_slot(0x10030), Some((0x10000, 0)));
        assert_eq!(render_slot(0x10030 + 55 * 0x48), Some((0x10000, 55)));
        assert!(render_slot(0x10020).is_none());
        assert!(render_slot(0x10031).is_none());
        assert!(render_slot(0x10030 + 56 * 0x48).is_none());
    }
    #[test]
    fn mapping_requires_valid_normalized_coordinates() {
        let mapping = unsafe {
            StageMapping::from_verified_alignment(
                0x10000,
                0x20000,
                Matrix([38400., 0., 0., 0., 0., 21600., 0., 0.]),
            )
        }
        .unwrap();
        near(
            mapping.map_point(Point(0.5, 0.5)).unwrap().twips,
            Point(19200., 10800.),
        );
        assert!(mapping.map_point(Point(-0.1, 0.5)).is_none());
        assert!(mapping.map_point(Point(0.5, f32::NAN)).is_none());
    }
    #[test]
    fn full_row_includes_padding_but_excludes_gap() {
        let world = Matrix([1., 0., 0., 1280., 0., 1., 0., 23040.]);
        let rect = full_row_bounds(Point(64., 1152.), Point(960., 128.), world).unwrap();
        assert!(rect.contains(world.inverse_point(Point(1281., 23041.)).unwrap()));
        assert!(rect.contains(world.inverse_point(Point(20479., 25599.)).unwrap()));
        assert!(!rect.contains(world.inverse_point(Point(1281., 25601.)).unwrap()));
    }
    #[test]
    fn full_row_rejects_stale_render_cache_or_changed_transform() {
        let world = Matrix([1., 0., 0., 1280., 0., 1., 0., 23040.]);
        assert!(full_row_bounds(Point(64., 1008.), Point(960., 128.), world).is_none());
        assert!(
            full_row_bounds(
                Point(64., 1152.),
                Point(960., 128.),
                Matrix([2., 0., 0., 1280., 0., 1., 0., 23040.])
            )
            .is_none()
        );
        assert!(full_row_bounds(Point(64., 1152.), Point(0., 128.), world).is_none());
    }
}
