//! Optional bounded asynchronous stderr writer. Preserve every complete
//! event; saturation applies backpressure instead of silently losing logs.
use std::io::{self, Write};
use std::sync::OnceLock;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::Duration;

enum Message {
    Event(Vec<u8>),
    Flush(SyncSender<()>),
}

static QUEUE: OnceLock<SyncSender<Message>> = OnceLock::new();
const CAPACITY: usize = 2048;

fn worker(mut out: impl Write, rx: Receiver<Message>) {
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Message::Event(bytes)) => {
                let _ = out.write_all(&bytes);
            }
            Ok(Message::Flush(ack)) => {
                let _ = out.flush();
                let _ = ack.send(());
            }
            Err(RecvTimeoutError::Timeout) => {
                let _ = out.flush();
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = out.flush();
                break;
            }
        }
    }
}

pub(super) fn start() -> bool {
    if QUEUE.get().is_some() {
        return true;
    }
    let (tx, rx) = mpsc::sync_channel(CAPACITY);
    match std::thread::Builder::new()
        .name("scarlett-log-writer".into())
        .spawn(move || {
            // Do not hold stderr's lock across a channel receive; panic and
            // emergency diagnostics can still use stderr directly.
            worker(io::BufWriter::with_capacity(64 * 1024, io::stderr()), rx);
        }) {
        Ok(_) => QUEUE.set(tx).is_ok() || QUEUE.get().is_some(),
        Err(_) => false,
    }
}

pub(super) struct EventWriter {
    bytes: Vec<u8>,
}
impl EventWriter {
    pub(super) fn new() -> Self {
        Self { bytes: Vec::new() }
    }
}
impl Write for EventWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Drop for EventWriter {
    fn drop(&mut self) {
        if self.bytes.is_empty() {
            return;
        }
        let bytes = std::mem::take(&mut self.bytes);
        let bytes = if let Some(tx) = QUEUE.get() {
            match tx.send(Message::Event(bytes)) {
                Ok(()) => return,
                Err(mpsc::SendError(Message::Event(bytes))) => bytes,
                Err(_) => return,
            }
        } else {
            bytes
        };
        let _ = io::stderr().write_all(&bytes);
    }
}

pub(super) fn flush() {
    if let Some(tx) = QUEUE.get() {
        let (ack, done) = mpsc::sync_channel(0);
        if tx.send(Message::Flush(ack)).is_ok() {
            let _ = done.recv();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_queue_preserves_complete_messages_and_flush() {
        let (tx, rx) = mpsc::sync_channel(2);
        let thread = std::thread::spawn(move || {
            let mut out = Vec::new();
            worker(&mut out, rx);
            out
        });
        for i in 0..1000 {
            tx.send(Message::Event(format!("event {i}\\n").into_bytes()))
                .unwrap();
        }
        let (ack, done) = mpsc::sync_channel(0);
        tx.send(Message::Flush(ack)).unwrap();
        done.recv().unwrap();
        drop(tx);
        let expected = (0..1000)
            .map(|i| format!("event {i}\\n"))
            .collect::<String>();
        assert_eq!(thread.join().unwrap(), expected.as_bytes());
    }
}
