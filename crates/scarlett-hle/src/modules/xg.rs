//! Import names used by older title images.
use crate::{HleModule, hle_export};
use pctex::{
    PcCreateTextureLayout as XGCreateTextureComputer,
    PcSuggestLayout as XGSuggestSwizzleMode,
};

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xg",
        dlls: &["xg_xs.dll"],
        exports: vec![
            hle_export!(XGCreateTextureComputer),
            hle_export!(XGSuggestSwizzleMode),
        ],
    }
}

#[cfg(test)]
#[test]
fn legacy_layout_exports() {
    assert_eq!(module().exports.len(), 2);
}
