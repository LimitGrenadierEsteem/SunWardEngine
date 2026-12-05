//! Correlate fence-confirmed GPU spans on a common QPC clock.
//! No timer-based retirement or additional marker submissions.
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_QUEUE_TIMELINE", true))
}

fn convert(tick: u64, gpu: u64, cpu: u64, gpu_hz: u64, qpc_hz: u64) -> Option<i64> {
    if gpu_hz == 0 || qpc_hz == 0 {
        return None;
    }
    let delta =
        (i128::from(tick) - i128::from(gpu)).checked_mul(i128::from(qpc_hz))? / i128::from(gpu_hz);
    i64::try_from(i128::from(cpu).checked_add(delta)?).ok()
}

/// Caller must have confirmed the fence covering both stamps.
pub(crate) fn report(queue: &ID3D12CommandQueue, kind: &str, from: u64, to: u64) {
    if !on() || from == 0 || to < from {
        return;
    }
    let (mut gpu, mut cpu, mut qpc_hz) = (0u64, 0u64, 0i64);
    // SAFETY: plain clock queries, no resource access.
    let gpu_hz = unsafe {
        if queue.GetClockCalibration(&mut gpu, &mut cpu).is_err() {
            return;
        }
        let Ok(hz) = queue.GetTimestampFrequency() else {
            return;
        };
        if windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut qpc_hz) == 0
            || qpc_hz <= 0
        {
            return;
        }
        hz
    };
    let Some(start_qpc) = convert(from, gpu, cpu, gpu_hz, qpc_hz as u64) else {
        return;
    };
    let Some(end_qpc) = convert(to, gpu, cpu, gpu_hz, qpc_hz as u64) else {
        return;
    };
    if end_qpc <= start_qpc {
        return;
    }
    tracing::info!(target: "scarlett_gpu::host", queue_id = queue.as_raw() as usize, queue_kind = kind,
        start_qpc, end_qpc, qpc_hz, gpu_hz, calibration_gpu = gpu, calibration_qpc = cpu,
        "queue_gpu_span");
}

pub(crate) struct SlotTimestamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
}

impl SlotTimestamps {
    pub(crate) fn new(device: &ID3D12Device, copy: bool) -> Option<Self> {
        if !on() {
            return None;
        }
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let mut heap = None;
        let mut back = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // SAFETY: sized feature query and owned allocations.
        unsafe {
            if copy {
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS3,
                        (&raw mut options).cast(),
                        std::mem::size_of_val(&options) as u32,
                    )
                    .ok()?;
                if !options.CopyQueueTimestampQueriesSupported.as_bool() {
                    return None;
                }
            }
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: if copy {
                            D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP
                        } else {
                            D3D12_QUERY_HEAP_TYPE_TIMESTAMP
                        },
                        Count: 2,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
                .ok()?;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
                .ok()?;
        }
        Some(Self {
            heap: heap?,
            back: back?,
        })
    }

    /// SAFETY: the list is open, the slot has no pending execution.
    pub(crate) unsafe fn begin(&self, list: &ID3D12GraphicsCommandList) {
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
    }
    /// SAFETY: same ownership as begin().
    pub(crate) unsafe fn end(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
        }
    }

    /// SAFETY: the owning slot fence has completed.
    pub(crate) unsafe fn report(&self, queue: &ID3D12CommandQueue, kind: &str) {
        // SAFETY: the caller checked the slot fence; no GPU access until reuse.
        unsafe {
            let Some(mapping) = crate::memory::read_mapping::ReadMapping::new(&self.back, None) else {
                return;
            };
            let p = mapping.ptr().cast::<u64>();
            let (a, b) = (p.read_volatile(), p.add(1).read_volatile());
            drop(mapping);
            report(queue, kind, a, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queue_clock_signed_conversion() {
        assert_eq!(convert(90, 100, 1000, 10, 100), Some(900));
        assert_eq!(convert(110, 100, 1000, 10, 100), Some(1100));
        assert_eq!(convert(100, 100, 1000, 0, 100), None);
        assert_eq!(convert(u64::MAX, 0, u64::MAX, 1, u64::MAX), None);
    }
}
