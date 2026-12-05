//! refresh policy.
use super::*;

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`SCARLETT_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
pub(super) fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh()
    })
}

/// Whether a submission's textures are brought up to date on several
/// threads (`SCARLETT_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
pub(super) fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh()
    })
}

/// `SCARLETT_FILLS_HERE=1` (off by default; live with `SCARLETT_AB`): a
/// submission's fills of upload memory are copied on the submitting thread,
/// in order, never handed to the `scarlett-wide` threads. The bytes and the
/// point where they are done are the same as with the threads (before the
/// next step that writes title memory and before the submission goes on),
/// so the picture is the same; only who copies them changes. The frame
/// timeline showed the submitting thread blocked in its deferred steps for
/// most of the frame with 3 ms of its own work (`cli\cfbase-frame.md`).
pub(super) fn fills_here() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("SCARLETT_FILLS_HERE") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("SCARLETT_FILLS_HERE"))
}
