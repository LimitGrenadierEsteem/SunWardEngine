//! Verified native GFx::Value adapter. No runtime objects outlive the caller.
//!
//! External Value is48 bytes with intrusive prev/next links. Guest-created
//! return values therefore live in stable Boxes, never in movable Rust slots.
//! Borrowed argument arrays are const-only conversions: ea9c60 reads their
//! type/data and creates its own AS3 references. They never own or release data.
//!
//! CreateObject14c4c60, GetMember595c10, SetMemberea9050,
//! Invokeead860 and Releaseeaec00 are proven at actual title call sites.
//! Every call must run on the current title UI/AS3 thread with a live root.
//!
//! API reference: help.autodesk.com/cloudhelp/ENU/Scaleform-Help/cpp_ref/00989.html

use std::ffi::CStr;

const CREATE: usize = 0x014c_4c60;
const GET: usize = 0x0059_5c10;
const SET: usize = 0x00ea_9050;
const INVOKE: usize = 0x00ea_d860;
const RELEASE: usize = 0x00ea_ec00;
const LOCAL_BOUNDS: usize = 0x045b_9d40;
const GRAPHICS_CLASS: usize = 0x01b5_e210;
// Each concrete character vtable is paired with its own proven bounds method.
// Live glyph02 uses the AS3 Sprite at6637080, whose bounds also include graphics.
const SPRITE_BOUNDS: [(usize, usize); 4] = [
    (0x0663_5100, LOCAL_BOUNDS),
    (0x0663_d2d0, LOCAL_BOUNDS),
    (0x0663_da30, LOCAL_BOUNDS),
    (0x0663_7080, 0x0511_ea20),
];

fn bounds_function(base: usize, vtable: usize) -> Option<usize> {
    let vtable_rva = vtable.checked_sub(base)?;
    let (_, function) = SPRITE_BOUNDS.iter().find(|(rva, _)| *rva == vtable_rva)?;
    base.checked_add(*function)
}

#[repr(C, align(16))]
struct Bounds([f32; 4]);
#[repr(C, align(16))]
struct Matrix([f32; 8]);
const IDENTITY: Matrix = Matrix([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

type LocalBounds = unsafe extern "win64" fn(usize, *mut Bounds, *const Matrix) -> *mut Bounds;
type GraphicsClass = unsafe extern "win64" fn(usize) -> usize;

type Create = unsafe extern "win64" fn(usize, *mut RawValue, *const i8, *const RawValue, u32);
type Get = unsafe extern "win64" fn(usize, usize, *const i8, *mut RawValue) -> u8;
type Set = unsafe extern "win64" fn(usize, usize, *const i8, *const RawValue) -> u8;
type Invoke =
    unsafe extern "win64" fn(usize, usize, *mut RawValue, *const i8, *const RawValue, usize) -> u8;
type Release = unsafe extern "win64" fn(*mut RawValue, usize);

#[repr(C, align(16))]
struct RawValue {
    previous: usize,
    next: usize,
    interface: usize,
    kind: u32,
    padding: u32,
    data: u64,
    auxiliary: u64,
}

impl RawValue {
    fn empty() -> Self {
        Self {
            previous: usize::MAX,
            next: usize::MAX,
            interface: 0,
            kind: 0,
            padding: 0,
            data: 0,
            auxiliary: 0,
        }
    }
}

pub(super) struct Value {
    raw: Box<RawValue>,
    base: usize,
}

impl Value {
    fn empty(base: usize) -> Self {
        Self {
            raw: Box::new(RawValue::empty()),
            base,
        }
    }

    pub(super) fn object(&self) -> Option<Object> {
        match self.raw.kind & 0x8f {
            8 | 9 | 10 if self.raw.data >= 0x10000 => Some(Object {
                address: self.raw.data as usize,
                kind: self.raw.kind & 0x8f,
            }),
            _ => None,
        }
    }

    pub(super) fn number(&self) -> Option<f64> {
        let value = match self.raw.kind & 0x8f {
            3 => self.raw.data as u32 as i32 as f64,
            4 => self.raw.data as u32 as f64,
            5 => f64::from_bits(self.raw.data),
            _ => return None,
        };
        value.is_finite().then_some(value)
    }

    pub(super) fn boolean(&self) -> Option<bool> {
        ((self.raw.kind & 0x8f) == 2).then_some(self.raw.data as u8 != 0)
    }

    // 596a99 writes managed-string type46;596aa3 stores the ASStringNode
    // itself at Value+20;596abb releases the same node's refcount+18.
    pub(super) fn text(&self, maximum: usize) -> Option<String> {
        if self.raw.kind & 0x8f != 6 || self.raw.kind & 0x40 == 0 {
            return None;
        }
        let node = self.raw.data as usize;
        let data = super::read_copy::<usize>(node)?;
        let length = super::read_copy::<u32>(node.checked_add(0x20)?)? as usize;
        if length > maximum {
            return None;
        }
        String::from_utf8(super::read_bytes(data, length)?).ok()
    }

    pub(super) fn argument(&self) -> Arg<'_> {
        Arg::Value(self)
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        if self.raw.kind & 0x40 != 0 && self.raw.data != 0 {
            // All owning Values are initialized by the validated guest API.
            // Its reference/list release uses the original stable address.
            let release: Release = unsafe { std::mem::transmute(self.base + RELEASE) };
            let data = self.raw.data as usize;
            unsafe { release(&mut *self.raw, data) };
            self.raw.kind = 0;
        }
    }
}

/// A synchronous, borrowed AS3 object. Never retain this across a title callback.
#[derive(Clone, Copy, Debug)]
pub(super) struct Object {
    pub(super) address: usize,
    kind: u32,
}

impl Object {
    /// Caller has proved the native resource's owning GFx Value is still live.
    pub(super) fn from_live_value(value_address: usize) -> Option<Self> {
        let kind = super::read_copy::<u32>(value_address.checked_add(0x18)?)? & 0x8f;
        let address = super::read_copy::<usize>(value_address.checked_add(0x20)?)?;
        (matches!(kind, 8 | 9 | 10) && address >= 0x10000).then_some(Self { address, kind })
    }

    /// The title is currently calling an AS3 member on this borrowed object.
    /// Its InstanceTraits discriminator must identify a display instance.
    pub(super) fn from_borrowed_display(address: usize) -> Option<Self> {
        let traits = super::read_copy::<usize>(address.checked_add(0x28)?)?;
        if super::read_copy::<u8>(traits.checked_add(0x88)?)? & 0x20 != 0 {
            return None;
        }
        let kind = super::read_copy::<u32>(traits.checked_add(0x90)?)?;
        (0x18..=0x23)
            .contains(&kind)
            .then_some(Self { address, kind: 10 })
    }

    pub(super) fn argument(self) -> Arg<'static> {
        Arg::Object(self)
    }
}

pub(super) enum Arg<'a> {
    Number(f64),
    Bool(bool),
    Text(&'a CStr),
    Object(Object),
    Value(&'a Value),
}

impl Arg<'_> {
    fn raw(&self) -> RawValue {
        let mut result = RawValue::empty();
        match self {
            Self::Number(value) => {
                result.kind = 5;
                result.data = value.to_bits();
            }
            Self::Bool(value) => {
                result.kind = 2;
                result.data = *value as u64;
            }
            Self::Text(value) => {
                result.kind = 6;
                result.data = value.as_ptr() as u64;
            }
            Self::Object(value) => {
                result.kind = value.kind;
                result.data = value.address as u64;
            }
            Self::Value(value) => {
                // Read-only borrowed argument, never linked into the owning
                // Value list or released. The original Box remains alive.
                result.interface = value.raw.interface;
                result.kind = value.raw.kind;
                result.data = value.raw.data;
                result.auxiliary = value.raw.auxiliary;
            }
        }
        result
    }
}

#[derive(Clone, Copy)]
pub(super) struct Native {
    base: usize,
    pub(super) root: usize,
}

impl Native {
    /// Root and all subsequently borrowed objects must be live on this thread.
    pub(super) fn new(base: usize, root: usize) -> Option<Self> {
        (super::read_copy::<usize>(root) == Some(base + super::ROOT_VTABLE))
            .then_some(Self { base, root })
    }

    /// The original getBounds(self) executes this exact Sprite accessor before
    /// allocating its Rectangle result. The console VM can have no Rectangle
    /// class at VM+3d0; avoid that allocation, retaining the same local bounds.
    pub(super) fn display_bounds(self, object: Object) -> Option<[f32; 4]> {
        let (character, function) = self.sprite_character(object)?;
        let mut bounds = Bounds([f32::NAN; 4]);
        let original: LocalBounds = unsafe { std::mem::transmute(function) };
        let out = &mut bounds as *mut Bounds;
        let returned = unsafe { original(character, out, &IDENTITY) };
        (returned == out && bounds.0.iter().all(|v| v.is_finite())).then_some(bounds.0)
    }

    fn sprite_character(self, object: Object) -> Option<(usize, usize)> {
        // AS3 DisplayObject+40 is its VM; root+88 is that same VM.
        let vm = super::read_copy::<usize>(object.address.checked_add(0x40)?)?;
        if vm < 0x10000 || Some(vm) != super::read_copy::<usize>(self.root.checked_add(0x88)?) {
            return None;
        }
        let character = super::read_copy::<usize>(object.address.checked_add(0x88)?)?;
        let vtable = super::read_copy::<usize>(character)?;
        let function = bounds_function(self.base, vtable)?;
        if super::read_copy::<usize>(vtable.checked_add(0x1f8)?) != Some(function) {
            return None;
        }
        Some((character, function))
    }

    /// Sprite::graphics (5a50490) lazily resolves Graphics through1b5e210.
    /// Resolve that same cache first and check it before the native getter's
    /// d04910 call, which dereferences the class without a null check.
    pub(super) fn graphics(self, sprite: Object) -> Option<Value> {
        let (character, _) = self.sprite_character(sprite)?;
        let vm = super::read_copy::<usize>(sprite.address.checked_add(0x40)?)?;
        if super::read_copy::<u8>(vm.checked_add(0xb8)?)? != 0
            || super::read_copy::<usize>(vm.checked_add(0x1c8)?)? < 0x10000
        {
            return None;
        }
        let resolver: GraphicsClass = unsafe { std::mem::transmute(self.base + GRAPHICS_CLASS) };
        let cache = unsafe { resolver(vm) };
        if cache != vm.checked_add(0x308)?
            || super::read_copy::<usize>(cache)? < 0x10000
            || super::read_copy::<u8>(vm.checked_add(0xb8)?)? != 0
        {
            return None;
        }
        let value = self.get(sprite, c"graphics")?;
        let graphics = value.object()?;
        // beginFill/drawRect dereference DrawingContext+40; beginFill also uses
        // the backing render character+48. Both are set by5a50490.
        if super::read_copy::<usize>(graphics.address.checked_add(0x40)?)? < 0x10000
            || super::read_copy::<usize>(graphics.address.checked_add(0x48)?)? != character
        {
            return None;
        }
        Some(value)
    }

    pub(super) fn create(self, class: &CStr, arguments: &[Arg<'_>]) -> Option<Value> {
        if arguments.len() > 8 {
            return None;
        }
        let args: Vec<RawValue> = arguments.iter().map(Arg::raw).collect();
        let mut value = Value::empty(self.base);
        let original: Create = unsafe { std::mem::transmute(self.base + CREATE) };
        unsafe {
            original(
                self.root,
                &mut *value.raw,
                class.as_ptr(),
                if args.is_empty() {
                    std::ptr::null()
                } else {
                    args.as_ptr()
                },
                args.len() as u32,
            )
        };
        value.object().map(|_| value)
    }

    pub(super) fn get(self, object: Object, name: &CStr) -> Option<Value> {
        let mut value = Value::empty(self.base);
        let original: Get = unsafe { std::mem::transmute(self.base + GET) };
        let ok = unsafe { original(self.root, object.address, name.as_ptr(), &mut *value.raw) };
        (ok != 0).then_some(value)
    }

    pub(super) fn set(self, object: Object, name: &CStr, argument: Arg<'_>) -> bool {
        let value = argument.raw();
        let original: Set = unsafe { std::mem::transmute(self.base + SET) };
        unsafe { original(self.root, object.address, name.as_ptr(), &value) != 0 }
    }

    pub(super) fn invoke(
        self,
        object: Object,
        method: &CStr,
        arguments: &[Arg<'_>],
    ) -> Option<Value> {
        if arguments.len() > 8 {
            return None;
        }
        let args: Vec<RawValue> = arguments.iter().map(Arg::raw).collect();
        let mut value = Value::empty(self.base);
        let original: Invoke = unsafe { std::mem::transmute(self.base + INVOKE) };
        let ok = unsafe {
            original(
                self.root,
                object.address,
                &mut *value.raw,
                method.as_ptr(),
                if args.is_empty() {
                    std::ptr::null()
                } else {
                    args.as_ptr()
                },
                args.len(),
            )
        };
        (ok != 0).then_some(value)
    }

    pub(super) fn number(self, object: Object, name: &CStr) -> Option<f64> {
        self.get(object, name)?.number()
    }

    pub(super) fn boolean(self, object: Object, name: &CStr) -> Option<bool> {
        self.get(object, name)?.boolean()
    }
}

pub(super) fn validate(base: usize, size: usize) -> bool {
    let signatures: &[(usize, &[u8])] = &[
        (
            GET,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0x98, 0x00, 0x00, 0x00, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x99, 0x88, 0x00, 0x00,
                0x00, 0x48, 0x8b, 0x89,
            ],
        ),
        (
            SET,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec,
                0x80, 0x04, 0x00, 0x00, 0x4c, 0x89, 0x44, 0x24, 0x28, 0x48, 0x89, 0xce, 0x48, 0x89,
                0xd3, 0x4c, 0x89, 0xc2,
            ],
        ),
        (
            INVOKE,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0x38, 0x01, 0x00, 0x00, 0x48, 0x89, 0xcb, 0x48, 0x8b, 0xb1, 0x88, 0x00, 0x00,
                0x00, 0x48, 0x8b, 0x89,
            ],
        ),
        (
            RELEASE,
            &[
                0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0xb8, 0x8f, 0x00, 0x00, 0x00, 0x23, 0x41, 0x18,
                0x44, 0x8d, 0x40, 0xf8, 0x41, 0x83, 0xf8, 0x03, 0x0f, 0x83, 0xb3, 0x00, 0x00, 0x00,
                0x44, 0x8b, 0x42, 0x08,
            ],
        ),
    ];
    let ordinary_api = signatures.iter().all(|(rva, bytes)| {
        super::inside(size, *rva, bytes.len())
            && super::read_bytes(base.saturating_add(*rva), bytes.len()).as_deref() == Some(*bytes)
    });
    // Complete-body guards: none of these functions contains a loader-rewritten
    // GS/TLS instruction. The bounds helper can recurse only through the title's
    // live display list, exactly as the original getBounds calculation did.
    let helpers: &[(usize, usize, u64)] = &[
        (0x045b9d40, 0x1d, 0xa1724a27b00a3db6),
        (0x0511e760, 0x1bc, 0xec51b003af7c5567),
        (0x0511ea20, 0x193, 0x2af3d0efe3379e4a),
        (0x01b5e210, 0xe1, 0x67f54389916fdd2d),
        (0x05a50490, 0xce, 0x985990f88361be8b),
        (0x01483390, 0x20, 0x170a4d23688b939b),
        (0x01a370f0, 0x3b, 0xef473547cb416e64),
    ];
    ordinary_api
        && helpers.iter().all(|(rva, length, expected)| {
            super::inside(size, *rva, *length)
                && super::read_bytes(base.saturating_add(*rva), *length)
                    .is_some_and(|bytes| fingerprint(&bytes) == *expected)
        })
        && SPRITE_BOUNDS.iter().all(|(rva, function)| {
            super::inside(size, *rva, 0x200)
                && super::inside(size, *function, 1)
                && super::read_copy::<usize>(base + rva + 0x1f8) == Some(base + function)
        })
}

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_accessor_matches_native_simd_storage() {
        assert_eq!(std::mem::size_of::<Bounds>(), 16);
        assert_eq!(std::mem::align_of::<Bounds>(), 16);
        assert_eq!(std::mem::size_of::<Matrix>(), 32);
        assert_eq!(std::mem::align_of::<Matrix>(), 16);
        assert_eq!(IDENTITY.0, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

        let base = 0x140000000;
        assert_eq!(
            bounds_function(base, base + 0x06637080),
            Some(base + 0x0511ea20)
        );
        assert_eq!(
            bounds_function(base, base + 0x06635100),
            Some(base + LOCAL_BOUNDS)
        );
        assert_eq!(bounds_function(base, base + 0x06637088), None);
        assert_eq!(bounds_function(base, base - 1), None);
        assert_eq!(bounds_function(usize::MAX - 7, usize::MAX), None);
    }

    #[test]
    fn external_value_has_proven_size_alignment_and_offsets() {
        assert_eq!(std::mem::size_of::<RawValue>(), 48);
        assert_eq!(std::mem::align_of::<RawValue>(), 16);
        assert_eq!(std::mem::offset_of!(RawValue, interface), 0x10);
        assert_eq!(std::mem::offset_of!(RawValue, kind), 0x18);
        assert_eq!(std::mem::offset_of!(RawValue, data), 0x20);
        assert_eq!(std::mem::offset_of!(RawValue, auxiliary), 0x28);
    }
}
