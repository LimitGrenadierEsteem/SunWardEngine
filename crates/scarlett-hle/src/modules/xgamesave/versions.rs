//! Atomic version commits, crash recovery, migration and disk usage.
use super::encoding::decode;
use super::*;

/// A committed version of a container.
pub(super) struct Version {
    pub(super) dir: PathBuf,
    /// The highest version number any entry in the container's folder
    /// carries, readable or not; the next commit goes above it.
    pub(super) highest: u64,
    pub(super) name: String,
    pub(super) display: String,
    /// Blob names; blob `i` is the file `i`.
    pub(super) blobs: Vec<String>,
}

impl Version {
    pub(super) fn blob(&self, i: usize) -> PathBuf {
        self.dir.join(i.to_string())
    }

    pub(super) fn sizes(&self) -> Vec<(String, u64)> {
        self.blobs
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), self.blob_size(i)))
            .collect()
    }
    pub(super) fn blob_size(&self, i: usize) -> u64 {
        std::fs::metadata(self.blob(i)).map_or(0, |m| m.len())
    }
    pub(super) fn total_size(&self) -> u64 {
        (0..self.blobs.len()).map(|i| self.blob_size(i)).sum()
    }
}

/// The manifest: length-prefixed strings (u32 LE): container name, display
/// name, then each blob name.
fn manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in [name, display].into_iter().chain(blobs.iter().copied()) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn parse_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

/// Windows errors that clear up by themselves while a virus scanner, the
/// indexer or an Explorer window holds a handle for a moment: access denied
/// (5), sharing violation (32), lock violation (33).
fn transient(e: &std::io::Error) -> bool {
    cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32 | 33))
}

/// Runs `op` again after a short wait while it fails with a [`transient`]
/// error (about two seconds in all).
fn retry<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut wait = 10;
    let mut tries = 1;
    loop {
        match op() {
            Err(e) if transient(&e) && tries < 12 => {
                std::thread::sleep(std::time::Duration::from_millis(wait));
                wait = (wait * 2).min(250);
                tries += 1;
            }
            other => return other,
        }
    }
}

/// Removes a leftover (an unfinished or an older version). What a scanner
/// still holds stays for the next time: it must never make the container
/// unreadable or unsavable, which loses the save (and with it the profile's
/// accepted terms, so the first-boot screens come back).
///
/// A leftover that will not go costs [`retry`]'s two seconds of sleep at
/// every look at its container, under the lock all save calls take: with
/// six of them the title's boot stood for minutes with nothing read
/// (cli/idle-waits.md). `SCARLETT_SAVE_NO_WAIT=1` (or `SCARLETT_SAVE_NO_WAIT`)
/// tries once, without sleeping, and leaves a leftover that stayed alone for
/// the rest of the run.
pub(super) fn discard(path: &Path) {
    static NO_WAIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static STAYED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    // On by default since 0.5.0 (REL050-ON); `=0` brings back the retries.
    let no_wait =
        *NO_WAIT.get_or_init(|| std::env::var_os("SCARLETT_SAVE_NO_WAIT").is_none_or(|v| v != "0"));
    let stayed = || STAYED.lock().unwrap_or_else(|e| e.into_inner());
    if no_wait && stayed().iter().any(|p| p == path) {
        return;
    }
    let began = std::time::Instant::now();
    let removed = if no_wait {
        remove_plainly(path)
    } else {
        retry(|| std::fs::remove_dir_all(path))
    };
    match removed {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            #[cfg(windows)]
            if super::super::waitlog::threshold_ms().is_some() {
                tracing::warn!(
                    "wait log: a save leftover was not removed after {} ms ({e}): {}",
                    began.elapsed().as_millis(),
                    path.display()
                );
            }
            tracing::debug!(path = %path.display(), %e, "game save: leftover not removed yet");
            if no_wait {
                stayed().push(path.to_path_buf());
            }
        }
    }
}

/// `remove_dir_all`, and where that fails, the folder's files one by one and
/// then the folder by its path. Under the user's profile on the PC this was
/// measured on, `remove_dir_all` removes the files and then fails on the
/// folder itself with a sharing violation every time, also for an empty
/// folder hours old, while `remove_dir` removes it at once: so every update
/// left its old version's folder behind, empty, for good.
pub(super) fn remove_plainly(path: &Path) -> std::io::Result<()> {
    let Err(first) = std::fs::remove_dir_all(path) else {
        return Ok(());
    };
    if first.kind() == std::io::ErrorKind::NotFound {
        return Err(first);
    }
    // Version folders hold files only; anything else stays, and the folder
    // with it.
    for entry in std::fs::read_dir(path)?.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_file()) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    std::fs::remove_dir(path)
}

/// The number of a version folder exactly as [`commit`] names it (`v1`,
/// `v2`, ...); `None` for anything else, such as `v01`, `v+1` or `v0`.
fn version_number(file: &str) -> Option<u64> {
    let digits = file.strip_prefix('v')?;
    if digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The names in version folder `dir`: container, display, blobs; `None` if
/// its manifest is missing or does not parse.
fn load(dir: &Path) -> std::io::Result<Option<(String, String, Vec<String>)>> {
    let bytes = match retry(|| std::fs::read(dir.join(MANIFEST))) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(mut names) = parse_manifest(&bytes) else {
        return Ok(None);
    };
    let blobs = names.split_off(2);
    let [name, display] = <[String; 2]>::try_from(names).expect("two names, checked by the parser");
    Ok(Some((name, display, blobs)))
}

/// The container's newest readable committed version, if any. Removes what
/// a crash left: unfinished versions, and versions older than that one.
/// An unreadable newer folder (a stray, or a broken manifest) is neither
/// taken nor removed, and never costs the version below it.
pub(super) fn current(dir: &Path) -> std::io::Result<Option<Version>> {
    let mut committed = Vec::new();
    let mut highest = 0;
    for entry in std::fs::read_dir(dir)?.flatten() {
        let file = entry.file_name();
        let file = file.to_string_lossy();
        if file.ends_with(".new") {
            discard(&entry.path());
        } else if let Some(n) = version_number(&file) {
            highest = highest.max(n);
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                committed.push(n);
            }
        }
    }
    committed.sort_unstable_by(|a, b| b.cmp(a));
    if committed.is_empty() {
        return Ok(None);
    }
    for (at, &number) in committed.iter().enumerate() {
        let version = dir.join(format!("v{number}"));
        let Some((name, display, blobs)) = load(&version)? else {
            continue;
        };
        for old in &committed[at + 1..] {
            discard(&dir.join(format!("v{old}")));
        }
        return Ok(Some(Version {
            dir: version,
            highest,
            name,
            display,
            blobs,
        }));
    }
    // Versions exist but none reads: keep them all, and refuse.
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "no save version has a readable manifest",
    ))
}

/// The version of container `name` in `dir`; none for a missing container
/// or another name that hashes alike.
pub(super) fn current_named(dir: &Path, name: &str) -> std::io::Result<Option<Version>> {
    match current(dir) {
        Ok(v) => Ok(v.filter(|v| v.name == name)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Where a crash test stops the process (test builds only).
pub(super) fn step() {
    #[cfg(test)]
    super::tests::crash_point();
}

/// A blob of a new version: new data, or the previous version's file.
pub(super) enum Source<'a> {
    Data(&'a [u8]),
    Kept(PathBuf),
}

/// Writes version `number` of the container in `dir` and commits it.
pub(super) fn commit(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, Source<'_>)],
) -> std::io::Result<()> {
    // A leftover staging folder that cannot be removed (a scanner holds it)
    // is not in the way: stage under another name.
    let mut staged = dir.join(format!("v{number}.new"));
    for n in 1..=8 {
        if !staged.exists() {
            break;
        }
        discard(&staged);
        if !staged.exists() {
            break;
        }
        staged = dir.join(format!("v{number}.{n}.new"));
    }
    std::fs::create_dir_all(&staged)?;
    let write = |path: PathBuf, data: &[u8]| -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(data)?;
        file.sync_all()
    };
    for (i, (_, source)) in blobs.iter().enumerate() {
        let path = staged.join(i.to_string());
        match source {
            Source::Data(data) => write(path, data)?,
            // Files are never changed in place, so sharing one is safe.
            Source::Kept(from) => {
                std::fs::hard_link(from, &path).or_else(|_| write(path, &std::fs::read(from)?))?
            }
        }
        step();
    }
    let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
    write(staged.join(MANIFEST), &manifest(name, display, &names))?;
    step();
    // The one step that commits (retried over a scanner's brief hold).
    if let Err(e) = retry(|| std::fs::rename(&staged, dir.join(format!("v{number}")))) {
        discard(&staged);
        return Err(e);
    }
    step();
    Ok(())
}

/// The containers under a provider's root, by exact name; containers in
/// the old one-file-per-blob layout are converted first.
pub(super) fn containers(root: &Path) -> Vec<(String, PathBuf)> {
    versions(root)
        .into_iter()
        .map(|(path, version)| (version.name, path))
        .collect()
}

/// Load each committed manifest only once per enumeration.
pub(super) fn versions(root: &Path) -> Vec<(PathBuf, Version)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        let file = entry.file_name().to_string_lossy().into_owned();
        if !path.is_dir() {
            continue;
        }
        if file.ends_with(".gone") {
            let _ = std::fs::remove_dir_all(&path);
        } else if file.contains('~') {
            if let Ok(Some(v)) = current(&path) {
                out.push((path, v));
            }
        } else if let Some(name) = decode(&file)
            && let Some(dir) = migrate(root, &name, &path)
        {
            if let Ok(Some(version)) = current_named(&dir, &name) {
                out.push((dir, version));
            }
        }
    }
    out.sort_by(|(a, va), (b, vb)| va.name.cmp(&vb.name).then_with(|| a.cmp(b)));
    out
}

/// Moves a container of the old layout (blob files named by encoded name,
/// a `.display` file) into a committed version, then removes it.
fn migrate(root: &Path, name: &str, old: &Path) -> Option<PathBuf> {
    let dir = container_dir(root, name);
    let done = current_named(&dir, name).ok()?.is_some(); // a crash after the commit
    if !done {
        let display = std::fs::read_to_string(old.join(".display")).unwrap_or_default();
        let mut blobs: Vec<(String, Vec<u8>)> = std::fs::read_dir(old)
            .ok()?
            .flatten()
            .filter_map(|e| {
                let blob = decode(e.file_name().to_str()?)?;
                Some((blob, std::fs::read(e.path()).ok()?))
            })
            .collect();
        blobs.sort();
        let sources: Vec<_> = blobs
            .iter()
            .map(|(n, d)| (n.as_str(), Source::Data(d)))
            .collect();
        commit(&dir, 1, name, &display, &sources).ok()?;
    }
    std::fs::remove_dir_all(old).ok()?;
    tracing::info!(container = name, "game save moved to the versioned layout");
    Some(dir)
}

pub(super) fn used_bytes(root: &Path) -> u64 {
    versions(root).iter().map(|(_, v)| v.total_size()).sum()
}
