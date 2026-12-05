//! Configure the process-wide D3D12 runtime before the first device.
use std::ffi::CStr;
use windows::Win32::Graphics::Direct3D12::{
    CLSID_D3D12SDKConfiguration, D3D12GetInterface, ID3D12DeviceFactory, ID3D12SDKConfiguration1,
};
use windows::core::PCSTR;

pub fn configure(version: u32, path: &CStr) -> windows::core::Result<()> {
    // SAFETY: called once during startup, before D3D12 device creation.
    unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config)?;
        let config = config.ok_or_else(windows::core::Error::empty)?;
        let factory: ID3D12DeviceFactory =
            config.CreateDeviceFactory(version, PCSTR(path.as_ptr().cast()))?;
        factory.ApplyToGlobalState()?;
    }
    Ok(())
}
