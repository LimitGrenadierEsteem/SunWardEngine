use std::os::windows::ffi::OsStrExt;
use std::time::{Duration, Instant};

use super::*;
use crate::modules::xgameruntime::method;

fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
    // SAFETY: every object here starts with the runtime header.
    method(unsafe { &*object.cast::<Object>() }, slot)
}

fn factory() -> *mut c_void {
    let mut factory = std::ptr::null_mut();
    assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
    factory
}

fn open(path: &std::path::Path) -> *mut c_void {
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
        call(factory(), 0x20);
    let mut file = std::ptr::null_mut();
    assert_eq!(
        open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
        S_OK
    );
    file
}

#[test]
fn archive_open_preserves_win32_failure_codes() {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = tempfile::tempdir().unwrap();
    let letter = super::super::files::mount(dir.path()).unwrap();
    let path = dir.path().join("busy.rpf");
    std::fs::write(&path, b"fixture").unwrap();
    let writer = std::fs::OpenOptions::new()
        .write(true)
        .share_mode(0)
        .open(&path)
        .unwrap();
    let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
        call(factory(), 0x20);
    for (name, expected) in [
        ("missing.rpf", 0x8007_0002_u32 as i32),
        ("busy.rpf", 0x8007_0020_u32 as i32),
    ] {
        let wide: Vec<u16> = format!("{letter}:/{name}").encode_utf16().chain([0]).collect();
        let mut file = std::ptr::null_mut();
        assert_eq!(open(factory(), wide.as_ptr(), std::ptr::null(), &mut file), expected);
        assert!(file.is_null());
    }
    drop(writer);
    assert_eq!(from_win32(&std::io::Error::from_raw_os_error(0)), 0x8000_4005_u32 as i32);
}

#[test]
fn factory_rejects_null_output_before_allocating_native_resources() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("null-output.bin");
    std::fs::write(&path, b"fixture").unwrap();
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let factory = factory();
    let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
        call(factory, 0x20);
    let status: extern "system" fn(*mut c_void, u32, *const c_char, *const Guid, Out) -> HRESULT =
        call(factory, 0x28);
    let queue: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
        call(factory, 0x50);
    let desc = QueueDesc {
        source_type: 0, capacity: 0x80, priority: 0, name: c"test".as_ptr(), unknown: 1,
    };
    assert_eq!(open(factory, wide.as_ptr(), std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
    assert_eq!(status(factory, 16, c"test".as_ptr(), std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
    assert_eq!(queue(factory, &desc, std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
    // The failed open did not leave a read handle that prevents deletion.
    std::fs::remove_file(path).unwrap();
}

#[test]
fn read_rejects_native_offset_overflow_before_touching_destination() {
    let (_dir, file) = file_with(b"fixture");
    let mut out = [0x5a; 8];
    let request = request(0, out.as_mut_ptr().cast(), out.len(), file.cast(), u64::MAX - 3, out.len());
    assert_eq!(read_into(&request, &mut out), Err(E_INVALIDARG));
    assert_eq!(out, [0x5a; 8]);
    let release: extern "system" fn(*mut c_void) -> u32 = call(file, 0x10);
    assert_eq!(release(file), 0);
}

fn status_array(capacity: u32) -> *mut c_void {
    let create: extern "system" fn(*mut c_void, u32, *const c_char, *const Guid, Out) -> HRESULT =
        call(factory(), 0x28);
    let mut array = std::ptr::null_mut();
    let name = c"test".as_ptr();
    assert_eq!(
        create(factory(), capacity, name, std::ptr::null(), &mut array),
        S_OK
    );
    array
}

fn new_queue(source_type: u64) -> *mut c_void {
    let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
        call(factory(), 0x50);
    let desc = QueueDesc {
        source_type,
        capacity: 0x80,
        priority: 0,
        name: c"test".as_ptr(),
        unknown: 1,
    };
    let mut queue = std::ptr::null_mut();
    assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
    queue
}

fn request(
    options: u64,
    destination: *mut c_void,
    destination_size: usize,
    source: *const c_void,
    offset: u64,
    source_size: usize,
) -> Request {
    Request {
        options,
        destination,
        page_offset: 0,
        destination_size: destination_size as u32,
        source,
        offset,
        source_size: source_size as u32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

fn enqueue(queue: *mut c_void, request: &Request) {
    let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
    f(queue, request);
}

fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
    let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
    f(queue, array, index);
}

fn void(object: *mut c_void, slot: usize) {
    let f: extern "system" fn(*mut c_void) = call(object, slot);
    f(object);
}

fn result(array: *mut c_void, index: u32) -> HRESULT {
    let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
    f(array, index)
}

/// Polls as the title does, then returns the entry's result.
fn wait(array: *mut c_void, index: u32) -> HRESULT {
    let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
    let start = Instant::now();
    while !done(array, index) {
        assert!(start.elapsed() < Duration::from_secs(10), "never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
    result(array, index)
}

fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.bin");
    std::fs::write(&path, bytes).unwrap();
    let file = open(&path);
    (dir, file)
}

fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
}

#[test]
fn request_layout_is_the_titles() {
    assert_eq!(size_of::<Request>(), 0x48);
    assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
    assert_eq!(std::mem::offset_of!(Request, source), 0x20);
    assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
    assert_eq!(std::mem::offset_of!(Request, name), 0x40);
    assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
}

fn compress_zlib(plain: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
    let (packed, rc) = zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    packed.to_vec()
}

#[test]
fn raw_and_zlib_reads_from_a_file() {
    let plain = pattern(300_000);
    let packed = compress_zlib(&plain);
    let mut contents = plain.clone();
    contents.extend_from_slice(&packed);
    let (_dir, file) = file_with(&contents);
    let (queue, array) = (new_queue(0), status_array(1));

    let mut raw = vec![0u8; 1000];
    let mut inflated = vec![0u8; plain.len()];
    let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
    enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
    let offset = plain.len() as u64;
    let zlib = request(
        ZLIB,
        at(&mut inflated),
        plain.len(),
        file,
        offset,
        packed.len(),
    );
    enqueue(queue, &zlib);
    enqueue_status(queue, array, 0);
    assert_eq!(result(array, 0), E_PENDING, "pending until done");
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    assert_eq!(raw, plain[5000..6000]);
    assert_eq!(inflated, plain);
    void(queue, 0x40);
}

#[test]
fn memory_sources_inflate_too() {
    let plain = pattern(70_000);
    let packed = compress_zlib(&plain);
    let (queue, array) = (new_queue(1), status_array(1));
    let mut out = vec![0u8; plain.len()];
    let options = ZLIB | MEMORY_SOURCE;
    let r = request(
        options,
        out.as_mut_ptr().cast(),
        out.len(),
        packed.as_ptr().cast(),
        0,
        packed.len(),
    );
    enqueue(queue, &r);
    enqueue_status(queue, array, 0);
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    assert_eq!(out, plain);
}

#[test]
fn statuses_complete_in_order_with_the_first_failure() {
    let contents = pattern(4096);
    let (_dir, file) = file_with(&contents);
    let (queue, array) = (new_queue(0), status_array(3));
    // Requests in flight together run in any order, so none of them
    // shares a destination (failed ones leave theirs undefined).
    let mut buffers = [[0u8; 16]; 5];
    let [failed, failed_too, out, other, bcpack] =
        buffers.each_mut().map(|b| b.as_mut_ptr().cast());

    // Segment 0: a read past the end, then a bad stream; the first wins.
    enqueue(queue, &request(0, failed, 16, file, 4090, 16));
    enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
    enqueue_status(queue, array, 0);
    // Segment 1: two reads.
    enqueue(queue, &request(0, other, 16, file, 0, 16));
    enqueue(queue, &request(0, out, 16, file, 100, 16));
    enqueue_status(queue, array, 1);
    void(queue, 0x30);
    // Segment 2: a BCPack request (BC7) whose stream is empty fails.
    with_test_tables();
    enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
    enqueue_status(queue, array, 2);
    void(queue, 0x30);

    assert_eq!(wait(array, 2), INVALID_DATA);
    assert_eq!(result(array, 0), END_OF_FILE);
    assert_eq!(result(array, 1), S_OK);
    assert_eq!(buffers[2], contents[100..116]);
    assert_eq!(buffers[3], contents[..16]);
}

#[test]
fn a_request_names_the_file_it_reads() {
    let (dir, file) = file_with(&[0u8; 64]);
    let mut out = [0u8; 16];
    let at = out.as_mut_ptr().cast();
    let from_file = request(ZLIB, at, 16, file, 0, 16);
    let path = dir.path().join("data.bin");
    assert_eq!(source_path(&from_file), path.to_string_lossy());
    let bytes = [0u8; 16];
    let from_memory = request(ZLIB | MEMORY_SOURCE, at, 16, bytes.as_ptr().cast(), 0, 16);
    assert_eq!(source_path(&from_memory), "memory");
    let unknown = request(ZLIB, at, 16, bytes.as_ptr().cast(), 0, 16);
    assert_eq!(source_path(&unknown), "?");
    // A stream of zeros does not inflate: the request fails as damaged data.
    assert_eq!(execute(&from_file), Err(INVALID_DATA));
}

#[test]
fn the_damaged_file_message_says_which_file_and_what_to_do() {
    let text = damaged_file_message(r"D:\game\levels.rpf", 8_297_846_416, 265);
    assert!(
        text.starts_with(r"ScarlettPort: the game file D:\game\levels.rpf "),
        "{text}"
    );
    assert!(text.contains("265 bytes at byte 8297846416"), "{text}");
    assert!(text.contains("0x80000003"), "{text}");
    assert!(text.contains("dump-manifest.log"), "{text}");
    assert!(text.ends_with('\n'));
}

#[test]
fn half_a_queue_waits_for_the_submit() {
    use crate::modules::pc_memory;
    // Two pages the title owns: the one its list still names from
    // earlier, and the one it maps for this batch when it submits.
    let mut pages = [0usize; 2];
    let mut n = 2;
    assert_eq!(
        pc_memory::PcAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
        1
    );
    let [stale, right] = pages;
    let plain = pattern(64);
    let mut list = [stale];
    let (queue, array) = (new_queue(1), status_array(1));
    // More than half of the queue's 128.
    for i in 0..100 {
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = i * 64;
        enqueue(queue, &r);
    }
    std::thread::sleep(Duration::from_millis(50));
    // SAFETY: our own list, which a worker may be reading.
    unsafe { std::ptr::write_volatile(list.as_mut_ptr(), right) };
    enqueue_status(queue, array, 0);
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    let bytes = |page: usize| -> Vec<u8> {
        pc_memory::page_window(&[page], 0, 6400)
            .unwrap()
            .bytes()
            .to_vec()
    };
    assert!(
        bytes(stale) == [0; 6400],
        "written to the page the list named before"
    );
    assert!(
        bytes(right) == plain.repeat(100),
        "not written to the page the list names"
    );
}

#[test]
fn a_full_queue_submits_itself() {
    let (_dir, file) = file_with(&pattern(64));
    let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
        call(factory(), 0x50);
    let desc = QueueDesc {
        source_type: 0,
        capacity: 4,
        priority: 1,
        name: c"small".as_ptr(),
        unknown: 1,
    };
    let mut queue = std::ptr::null_mut();
    assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
    let array = status_array(1);
    let mut outs = [[0u8; 16]; 4];
    for out in &mut outs[..2] {
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
    }
    enqueue_status(queue, array, 0);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(result(array, 0), E_PENDING, "three of four: not submitted");
    // One more than fits: would wait for good.
    for out in &mut outs[2..] {
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
    }
    assert_eq!(wait(array, 0), S_OK);
    void(queue, 0x40);
    assert!(outs[..2].iter().all(|out| out[..] == pattern(64)[8..24]));
}

#[test]
fn empty_destinations_skip_page_lookup_but_validate_the_fill() {
    // A nonzero offset in an empty range must not access the page list.
    assert!(read_list(std::ptr::null(), PAGE - 1, 0).is_empty());
    assert!(page_list(std::ptr::null(), PAGE - 1, 0).is_empty());
    let mut r = request(PAGE_DESTINATION, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
    r.page_offset = 7;
    let mut calls = 0;
    assert_eq!(into_destination(&r, 0, |out| {
        assert!(out.is_empty());
        calls += 1;
        Ok(0)
    }), Ok(()));
    assert_eq!(calls, 1);
    assert_eq!(into_destination(&r, 0, |_| Err(INVALID_DATA)), Err(INVALID_DATA));
    assert_eq!(into_pages(&[], 7, 0, |_| Ok(0)), Ok(()));
    r.options = 0;
    assert_eq!(into_destination(&r, 0, |_| Ok(0)), Ok(()));
}

#[test]
fn page_list_refresh_reuses_the_snapshot_allocation() {
    let mut list = [11usize, 22, 33];
    let mut snapshot = read_list(list.as_ptr(), PAGE - 1, PAGE + 2);
    assert_eq!(snapshot, list);
    let at = snapshot.as_ptr();
    let capacity = snapshot.capacity();
    for i in 0..64 {
        list[1] = i;
        assert!(!list_matches(list.as_ptr(), &snapshot));
        refresh_list(list.as_ptr(), &mut snapshot);
        assert!(list_matches(list.as_ptr(), &snapshot));
        assert_eq!(snapshot, list);
        assert_eq!(snapshot.as_ptr(), at);
        assert_eq!(snapshot.capacity(), capacity);
    }
}

#[test]
fn a_list_that_changes_during_the_write_has_its_new_pages_written() {
    use crate::modules::pc_memory;
    let mut pages = [0usize; 4];
    let mut n = 4;
    assert_eq!(
        pc_memory::PcAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
        1
    );
    // In place (consecutive pages) and through a buffer.
    for old in [[pages[0], pages[1]], [pages[1], pages[0]]] {
        let new = [pages[3], pages[2]];
        let mut list = old;
        let at = list.as_mut_ptr();
        let len = PAGE + 100;
        let r = request(PAGE_DESTINATION, at.cast(), len, std::ptr::null(), 0, len);
        let mut runs = 0;
        let written = into_destination(&r, len, |out| {
            runs += 1;
            out.fill(0xa5);
            // SAFETY: our own list.
            unsafe { at.cast::<[usize; 2]>().write_volatile(new) };
            Ok(out.len())
        });
        assert_eq!((written, runs), (Ok(()), 2));
        assert!(
            pc_memory::page_window(&new[..1], 0, PAGE)
                .unwrap()
                .bytes()
                .iter()
                .all(|&b| b == 0xa5)
        );
        assert!(
            pc_memory::page_window(&new[1..], 0, 100)
                .unwrap()
                .bytes()
                .iter()
                .all(|&b| b == 0xa5)
        );
        for page in new {
            pc_memory::page_window(&[page], 0, PAGE).unwrap().bytes().fill(0);
        }
    }
}

#[test]
fn a_read_into_memory_guarded_for_a_moment_is_tried_again() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    let plain = pattern(3 * 4096);
    let (_dir, file) = file_with(&plain);
    // SAFETY: a fresh allocation; its middle page is read-only until the
    // thread opens it, as a guard of the GPU side's would be.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            plain.len(),
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    let protect = move |to| {
        let mut old = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect((at + 4096) as *const _, 4096, to, &mut old) }
    };
    assert_ne!(protect(PAGE_READONLY), 0);
    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        protect(PAGE_READWRITE)
    });
    let r = request(0, at as *mut c_void, plain.len(), file, 0, plain.len());
    assert_eq!(execute(&r), Ok(()));
    assert_ne!(opener.join().unwrap(), 0);
    // SAFETY: as above, all of it readable.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(at as *const u8, plain.len()) },
        plain
    );
}

/// What ways of reading a file give, at `SCARLETT_BENCH_FILE` (a file of
/// the title's, only read): 24 threads, requests of 48 KiB at random,
/// first from places nobody read lately, then the same once more.
/// `SCARLETT_BENCH_FILE=... cargo test --release -p scarlett-hle --lib
/// read_bench -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark"]
fn read_bench() {
    const THREADS: usize = 24;
    const SIZE: usize = 48 << 10;
    const READS: usize = 12_000;
    let path = std::env::var("SCARLETT_BENCH_FILE").expect("SCARLETT_BENCH_FILE");
    let len = std::fs::metadata(&path).unwrap().len();
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for round in 0..2 {
        for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
            let file = Files::open_for_test(&path, mode);
            let at: Vec<u64> = (0..READS)
                .map(|_| random() % (len - SIZE as u64) & !15)
                .collect();
            for pass in ["cold", "again"] {
                let next = std::sync::atomic::AtomicUsize::new(0);
                let busy = AtomicU64::new(0);
                let start = Instant::now();
                std::thread::scope(|s| {
                    for _ in 0..THREADS {
                        s.spawn(|| {
                            let mut out = vec![0u8; SIZE];
                            while let Some(&at) = at.get(next.fetch_add(1, Ordering::Relaxed)) {
                                let began = Instant::now();
                                let mut done = 0;
                                while done < SIZE {
                                    done +=
                                        file.read_at(&mut out[done..], at + done as u64).unwrap();
                                }
                                busy.fetch_add(
                                    began.elapsed().as_micros() as u64,
                                    Ordering::Relaxed,
                                );
                            }
                        });
                    }
                });
                let took = start.elapsed().as_secs_f64();
                println!(
                    "{round} {mode:?} {pass}: {:.0} MB/s, {:.2} ms a read",
                    (READS * SIZE) as f64 / took / 1e6,
                    busy.load(Ordering::Relaxed) as f64 / READS as f64 / 1e3
                );
            }
        }
    }
}

/// Every way of reading a file gives its bytes, also past its end.
#[test]
fn every_way_of_reading_gives_the_same_bytes() {
    let plain = pattern(300_001);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.bin");
    std::fs::write(&path, &plain).unwrap();
    for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
        let file = Files::open_for_test(path.to_str().unwrap(), mode);
        for (at, len) in [
            (0, 4096),
            (1, 100),
            (4095, 2),
            (8192, 200_000),
            (12_345, 250_000),
            (299_990, 11),
            (300_000, 1),
        ] {
            let mut out = vec![0u8; len];
            let mut done = 0;
            while done < len {
                let n = file.read_at(&mut out[done..], (at + done) as u64).unwrap();
                assert_ne!(n, 0, "{mode:?} {at} {len}");
                done += n;
            }
            assert!(out == plain[at..at + len], "{mode:?} {at} {len}");
        }
        let mut out = [0u8; 16];
        assert_eq!(file.read_at(&mut out, 299_999).unwrap(), 2, "{mode:?}");
        assert_eq!(file.read_at(&mut out, 300_001).unwrap(), 0, "{mode:?}");
        assert_eq!(file.read_at(&mut out, 400_000).unwrap(), 0, "{mode:?}");
    }
}

/// Lanes without workers: what `start` picks, and when statuses land.
fn lanes(staging: u64) -> Lanes {
    Lanes {
        lanes: HashMap::new(),
        next_id: 0,
        next_seq: 0,
        staged: 0,
        staging,
        starved: false,
        clock: [0; 3],
        now: 0,
        lane_now: [0; 3],
        done: Default::default(),
        refused: 0,
        bcpack: Default::default(),
        since: None,
    }
}

fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
    let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
    (r.destination_size, r.source_size) = (size, size);
    let lane = lanes.lanes.get_mut(&id).unwrap();
    let note = Note::default();
    lane.unsubmitted
        .push(Command::Read(Read { request: r, note }));
}

#[test]
fn priorities_share_by_bytes_about_tenfold() {
    let mut l = lanes(STAGING);
    l.lanes.insert(0, Lane::new(0, 4096));
    l.lanes.insert(1, Lane::new(1, 4096));
    l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
    for _ in 0..400 {
        for id in 0..3 {
            read(&mut l, id, 0, 4096);
        }
    }
    (0..3).for_each(|id| l.submit(id, false));
    let mut started = [0u32; 3];
    for _ in 0..330 {
        let job = l.start().unwrap();
        started[job.lane as usize] += 1;
        l.finish(&job, Ok(()));
    }
    // Normal gets about a tenth of what high and real-time get together.
    assert_eq!(started[1] + started[2], 300, "{started:?}");
    assert_eq!(started[0], 30, "{started:?}");
    assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
}

#[test]
fn single_pass_selection_matches_two_pass_reference() {
    let mut l = lanes(STAGING);
    // Include empty lanes, class ties, lane ties and different request sizes.
    for id in 0..96 {
        l.lanes.insert(id, Lane::new((id % 3) as i8 - 1, 64));
        if id % 7 != 0 {
            for n in 0..(1 + id % 5) {
                read(&mut l, id, 0, (1 + (id + n) % 13) as u32 * 4096);
            }
            l.submit(id, false);
        }
    }
    loop {
        let expected = {
            let busy = || l.lanes.iter().filter(|(_, lane)| !lane.reads.is_empty());
            busy().map(|(_, lane)| (l.clock[lane.class], lane.class)).min()
                .and_then(|(_, class)| {
                    busy().filter(|(_, lane)| lane.class == class)
                        .map(|(&id, lane)| (lane.clock, lane.reads.front().unwrap().0, id))
                        .min()
                        .map(|(_, _, id)| id)
                })
        };
        match (expected, l.start()) {
            (Some(id), Some(job)) => {
                assert_eq!(job.lane, id);
                l.finish(&job, Ok(()));
            }
            (None, None) => break,
            _ => panic!("scheduler selection changed"),
        }
    }
}

#[test]
fn staging_bounds_compressed_bytes_in_flight() {
    let mut l = lanes(100);
    l.lanes.insert(0, Lane::new(0, 64));
    read(&mut l, 0, ZLIB, 60);
    read(&mut l, 0, ZLIB, 60);
    read(&mut l, 0, 0, 1000); // raw: straight to its destination
    l.submit(0, false);
    let first = l.start().unwrap();
    assert!(l.start().is_none(), "60 + 60 > 100");
    l.finish(&first, Ok(()));
    let second = l.start().unwrap();
    let raw = l.start().unwrap();
    assert_eq!((second.staging, raw.staging), (60, 0));
    // Alone, a request larger than the buffer still runs.
    read(&mut l, 0, ZLIB, 500);
    l.submit(0, false);
    assert!(l.start().is_none());
    l.finish(&second, Ok(()));
    assert!(l.start().is_some());
}

#[test]
fn a_status_waits_for_every_earlier_read() {
    let mut l = lanes(STAGING);
    l.lanes.insert(0, Lane::new(0, 64));
    let array = status_array(2).cast::<Instance<StatusArray>>();
    let status = |index| {
        add_ref_instance(array);
        Command::Status(Status {
            array,
            index,
            enqueued: 0,
        })
    };
    read(&mut l, 0, 0, 16);
    read(&mut l, 0, 0, 16);
    l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
    read(&mut l, 0, 0, 16);
    l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
    // SAFETY: an array we created.
    for entry in unsafe { &(*array).state.entries }.iter() {
        entry.store(E_PENDING, Ordering::Release);
    }
    l.submit(0, false);
    let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
    // The last read and the first finish; the second then fails.
    l.finish(&jobs[2], Ok(()));
    l.finish(&jobs[0], Ok(()));
    let results = || (result(array.cast(), 0), result(array.cast(), 1));
    assert_eq!(results(), (E_PENDING, E_PENDING));
    l.finish(&jobs[1], Err(INVALID_DATA));
    assert_eq!(results(), (INVALID_DATA, S_OK));
}

#[test]
fn zlib_then_bcpack() {
    with_test_tables();
    let packed = compress_zlib(&BC4_STREAM);
    let (_dir, file) = file_with(&packed);
    let (queue, array) = (new_queue(0), status_array(1));
    let mut out = [0u8; 16];
    let options = ZLIB | 4 << 1;
    let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
    r.intermediate_size = BC4_STREAM.len() as u32;
    enqueue(queue, &r);
    enqueue_status(queue, array, 0);
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    assert_eq!(out, bc4_blocks());
}

/// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
/// next 3 bits), in a folder kept for the test process.
fn with_test_tables() {
    static DIR: OnceLock<()> = OnceLock::new();
    DIR.get_or_init(|| {
        let mut t = Vec::new();
        for m in 0..128 {
            let g = m / 16;
            for b in 0..9 {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend([0; 256 + 64 + 256]);
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
        t.resize(bcpack::TABLES_SIZE, 0);
        let dir = tempfile::tempdir().unwrap().keep();
        std::fs::write(dir.join("tables.bin"), t).unwrap();
        use_bcpack_tables(dir);
    });
}

/// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
/// indices p -> p & 7, then the same block plus 1 everywhere.
const BC4_STREAM: [u8; 88] = [
    0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24, 0x24, 2, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0, 0x20, 0x68, 0xb0,
    0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// What `BC4_STREAM` unpacks to.
fn bc4_blocks() -> [u8; 16] {
    let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
    let block = |e0: u64, e1: u64, add: usize| {
        let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
        (e0 | e1 << 8 | bits).to_le_bytes()
    };
    let mut out = [0; 16];
    out[..8].copy_from_slice(&block(138, 125, 0));
    out[8..].copy_from_slice(&block(139, 126, 1));
    out
}

#[test]
fn bcpack_requests_unpack_into_the_destination() {
    with_test_tables();
    let mut contents = pattern(100);
    contents.extend_from_slice(&BC4_STREAM);
    let (_dir, file) = file_with(&contents);
    let (queue, array) = (new_queue(0), status_array(1));
    let mut out = [0u8; 16];
    enqueue(
        queue,
        &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88),
    );
    enqueue_status(queue, array, 0);
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    assert_eq!(out, bc4_blocks());
}

#[test]
fn a_closed_queue_completes_nothing() {
    let (_dir, file) = file_with(&pattern(64));
    let (queue, array) = (new_queue(0), status_array(1));
    let mut out = [0u8; 16];
    enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
    enqueue_status(queue, array, 0);
    void(queue, 0x40);
    void(queue, 0x30);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(result(array, 0), E_PENDING);
    assert_eq!(out, [0; 16]);
}

#[test]
fn physical_page_destinations() {
    use crate::modules::pc_memory;
    let mut pages = [0usize; 2];
    let mut n = 2;
    assert_eq!(
        pc_memory::PcAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
        1
    );
    // Where the title would see them: a reservation of 64 KiB pages.
    let mapped = pc_memory::PcVirtualAlloc(
        std::ptr::null_mut(),
        2 * PAGE,
        0x2000 | 0x2040_0000, // reserve, 64 KiB pages
        0,
        0x04,
    );
    assert!(!mapped.is_null());
    assert_eq!(
        pc_memory::PcMapPhysicalPages(mapped, 2, pages.as_ptr()),
        mapped
    );

    let plain = pattern(100);
    let (queue, array) = (new_queue(1), status_array(1));
    let mut r = request(
        PAGE_DESTINATION | MEMORY_SOURCE,
        pages.as_mut_ptr().cast(),
        plain.len(),
        plain.as_ptr().cast(),
        0,
        plain.len(),
    );
    r.page_offset = (PAGE - 40) as u64; // across the page boundary
    enqueue(queue, &r);
    enqueue_status(queue, array, 0);
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    // SAFETY: both pages are mapped read-write.
    let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
    assert_eq!(seen, plain);
}
#[test]
fn zlib_into_pages_in_place_and_across_allocations() {
    use crate::modules::pc_memory;
    let allocate = |n: usize| {
        let (mut pages, mut given) = (vec![0usize; n], n);
        assert_eq!(
            pc_memory::PcAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        pages
    };
    let (a, b) = (allocate(3), allocate(1));
    let plain = pattern(2 * PAGE + 100);
    let packed = compress_zlib(&plain);
    // One allocation's pages in order (one window), then pages of two
    // (through a buffer), both from 50 bytes into the first.
    let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
    let (queue, array) = (new_queue(1), status_array(1));
    for pages in &mut destinations {
        let mut r = request(
            ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        r.page_offset = 50;
        enqueue(queue, &r);
    }
    enqueue_status(queue, array, 0);
    void(queue, 0x30);
    assert_eq!(wait(array, 0), S_OK);
    for pages in &destinations {
        let mapped = pc_memory::PcVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            pc_memory::PcMapPhysicalPages(mapped, 3, pages.as_ptr()),
            mapped
        );
        // SAFETY: all three pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
        assert!(seen[..50].iter().all(|&b| b == 0));
        assert_eq!(seen[50..50 + plain.len()], plain);
        assert_eq!(
            pc_memory::PcMapPhysicalPages(mapped, 3, std::ptr::null()),
            mapped
        );
    }
    assert_eq!(pc_memory::PcFreePhysicalPages(3, a.as_ptr()), 1);
    assert_eq!(pc_memory::PcFreePhysicalPages(1, b.as_ptr()), 1);
}

#[test]
fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
    let plain = pattern(65_537);
    let packed = compress_zlib(&plain);

    // Exact fit.
    let mut exact = vec![0u8; plain.len()];
    assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
    assert_eq!(exact, plain);

    // Short stream into a larger buffer passes and returns bytes written;
    // guard bytes outside the slice passed to `inflate` stay untouched.
    let mut larger = vec![0xAA; plain.len() + 64];
    assert_eq!(
        inflate(&packed, &mut larger[..plain.len() + 32]),
        Ok(plain.len())
    );
    assert_eq!(&larger[..plain.len()], &plain[..]);
    assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

    // Empty valid stream passes for empty or non-empty destinations.
    let empty = compress_zlib(&[]);
    assert_eq!(inflate(&empty, &mut []), Ok(0));
    let mut scratch = [0x55u8; 4];
    assert_eq!(inflate(&empty, &mut scratch), Ok(0));

    // Oversized stream (destination too small, including empty) fails.
    let mut small = vec![0u8; plain.len() - 1];
    assert_eq!(inflate(&packed, &mut small), Err(INVALID_DATA));
    assert_eq!(inflate(&packed, &mut []), Err(INVALID_DATA));

    // Truncated stream (missing trailer or payload bytes) fails.
    let mut out = vec![0u8; plain.len()];
    assert_eq!(
        inflate(&packed[..packed.len() - 1], &mut out),
        Err(INVALID_DATA)
    );
    assert_eq!(
        inflate(&packed[..packed.len() / 2], &mut out),
        Err(INVALID_DATA)
    );
    assert_eq!(inflate(&[], &mut out), Err(INVALID_DATA));

    // Corrupt Adler-32 trailer fails.
    let mut bad_adler = packed.clone();
    *bad_adler.last_mut().unwrap() ^= 1;
    assert_eq!(inflate(&bad_adler, &mut out), Err(INVALID_DATA));

    // Corrupt header/payload fails, and subsequent valid inflate on the
    // same thread still succeeds (verifies thread-local state reset).
    let mut bad_body = packed.clone();
    bad_body[2] ^= 0xFF;
    assert_eq!(inflate(&bad_body, &mut out), Err(INVALID_DATA));
    assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
    assert_eq!(out, plain);
}
