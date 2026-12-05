//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod pso_cache;
pub mod pso_state;
pub mod sgd5;

/// A measured identity of an on-disk title executable.
/// Recognition does not establish a supported gameplay ABI or safe native calls.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the on-disk input before runtime preparation, hex.
    /// Existing external patches are part of this identity.
    pub blake3: &'static str,
}

/// Measured executable identities, not gameplay support or capability declarations.
/// The PC auto-profile identity includes the reviewed external patch.
pub const KNOWN_BUILDS: &[KnownBuild] = &[
    KnownBuild {
        label: "Scarlett 1.0.2.1 / PC auto-profile (gameplay ABI unverified)",
        blake3: "0f74e44f2fef3890197f654815632aa8bdf41afb82bdee38ab4f1345c8e7d182",
    },
    KnownBuild {
        label: "Scarlett 1.0.2.1 / PC auto-profile / wrapper 9.9.27.0 (gameplay ABI unverified)",
        blake3: "95c24bede05a86a50481df15412d59dc117a6b949bc190ceff1084e4fb3a22f9",
    },
];

/// Looks up a measured on-disk build identity by its executable's BLAKE3 hash.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod known_build_tests {
    #[test]
    fn current_guest_build_is_recognized_by_inner_payload_hash() {
        let hash = "95c24bede05a86a50481df15412d59dc117a6b949bc190ceff1084e4fb3a22f9";
        let build = super::identify(hash).expect("current guest PE identity");
        assert!(build.label.contains("9.9.27.0"));
        assert!(super::identify(&hash.to_uppercase()).is_some());
    }
}
