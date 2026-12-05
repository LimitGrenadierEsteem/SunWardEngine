use scarlett_shader::{Container, FourCC, gfx10, ir, native_programs, emit};
use std::{collections::BTreeMap, env, fs};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};

fn inspect_adapters() {
    unsafe {
        let factory: IDXGIFactory4 = match CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) {
            Ok(x) => x, Err(e) => { println!("DXGI_FACTORY_ERROR {e}"); return; }
        };
        for index in 0..16 {
            let adapter: IDXGIAdapter1 = match factory.EnumAdapters1(index) {
                Ok(x) => x, Err(_) => break,
            };
            let desc = match adapter.GetDesc1() { Ok(x) => x, Err(_) => continue };
            let len = desc.Description.iter().position(|&x| x == 0).unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]);
            let mut device: Option<ID3D12Device> = None;
            let made = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_ok();
            if !made {
                println!("ADAPTER index={index} name={name:?} vendor={:#06x} device={:#06x} d3d12=false", desc.VendorId, desc.DeviceId);
                continue;
            }
            let device = device.unwrap();
            let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            let wave_ok = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut waves).cast(), size_of_val(&waves) as u32).is_ok();
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            let sm_ok = device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32).is_ok();
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            let opt_ok = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32).is_ok();
            println!("ADAPTER index={index} name={name:?} vendor={:#06x} device={:#06x} d3d12=true sm66={} sm={:#x} wave_query={} wave_min={} wave_max={} wave_ops={} resource_binding_tier={:?} typed_uav_additional={}",
                desc.VendorId, desc.DeviceId, sm_ok && sm.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0,
                sm.HighestShaderModel.0, wave_ok, waves.WaveLaneCountMin, waves.WaveLaneCountMax,
                wave_ok && waves.WaveOps.as_bool(), if opt_ok { options.ResourceBindingTier.0 } else { 0 },
                opt_ok && options.TypedUAVLoadAdditionalFormats.as_bool());
        }
        let mut default_device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut default_device).is_ok() {
            if let Some(device) = default_device {
                if let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()) {
                    if let Ok(desc) = adapter.GetDesc1() {
                        let len = desc.Description.iter().position(|&x| x == 0).unwrap_or(desc.Description.len());
                        println!("DEFAULT_D3D12_ADAPTER name={:?} vendor={:#06x} device={:#06x}", String::from_utf16_lossy(&desc.Description[..len]), desc.VendorId, desc.DeviceId);
                    }
                }
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    inspect_adapters();
    let path = env::args().nth(1).ok_or("usage: inspect_capture <shader.cdxil> [wide|deny]")?;
    let mode = env::args().nth(2).unwrap_or_else(|| "wide".to_owned());
    unsafe {
        env::set_var("SCARLETT_WAVE_WHY", "1");
        env::set_var("SCARLETT_GROUP_SYNC", "1");
        if mode == "deny" {
            env::set_var("SCARLETT_WAVE_WIDE", "0");
            env::set_var("SCARLETT_WAVE_WIDE_DENY_HASH", "a1bf269d5b19f025");
        } else {
            env::set_var("SCARLETT_WAVE_WIDE", "1");
            env::set_var("SCARLETT_WAVE_WIDE_DENY_HASH", "0000000000000000");
        }
    }
    let bytes = fs::read(&path)?;
    let container = Container::parse(&bytes)?;
    println!("CONTAINER path={} bytes={} digest={}", path, bytes.len(),
        container.digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
    println!("PARTS {:?}", container.parts.iter().map(|p| (p.fourcc, p.data.len())).collect::<Vec<_>>());
    let part = container.part(FourCC::DXIL).or_else(|| container.part(FourCC::ACCC))
        .ok_or("no DXIL/ACCC part")?;
    let programs = native_programs(part.data)?;
    println!("NATIVE_PROGRAMS {}", programs.len());
    for (n, p) in programs.iter().enumerate() {
        println!("PROGRAM {} stage={:?} wave64={} vgprs={} code_bytes={} io={:?}", n, p.stage, p.wave64, p.vgprs, p.code.len(), p.io);
        if let scarlett_shader::native::StageIo::Cs(cs) = p.io {
            println!("COMPUTE_LDS_BYTES {}", cs.lds_bytes());
        }
        println!("ROOT_LAYOUT {:?}", p.layout);
        println!("USED_RESOURCES {:?}", p.used);
        let decoded = gfx10::decode(&p.code)?;
        let mut counts = BTreeMap::<String, usize>::new();
        for i in &decoded { *counts.entry(i.name().unwrap_or("<unknown>").to_string()).or_default() += 1; }
        println!("ISA_INSTRUCTIONS {} distinct={}", decoded.len(), counts.len());
        for (op, count) in counts { println!("ISA {} {}", op, count); }
        match ir::build(&p.code, p.wave64, p.vgprs) {
            Ok(program) => {
                println!("IR blocks={} inputs={} wave64={}", program.blocks.len(), program.inputs.len(), program.wave64);
                let mut barriers = 0usize;
                let mut waves = BTreeMap::<String, usize>::new();
                let mut atomics = 0usize;
                let mut lds = 0usize;
                let mut branches = 0usize;
                for (bi, b) in program.blocks.iter().enumerate() {
                    branches += usize::from(matches!(b.exit, ir::Exit::Branch { .. }));
                    for (ii, inst) in b.insts.iter().enumerate() {
                        let name = inst.name();
                        if name.contains("barrier") { barriers += 1; println!("IR_BARRIER block={} inst={} offset={:#x} name={} reads={} writes={}", bi, ii, inst.machine.offset, name, inst.reads.len(), inst.writes.len()); }
                        if name.contains("atomic") || name.starts_with("ds_") && name.contains("add") { atomics += 1; }
                        if name.starts_with("ds_") { lds += 1; }
                        if name.contains("wave") || name.contains("readlane") || name.contains("permlane") { *waves.entry(name.to_string()).or_default() += 1; }
                    }
                }
                println!("IR_SUMMARY blocks={} branches={} barriers={} atomics={} ds_ops={}", program.blocks.len(), branches, barriers, atomics, lds);
                for (bi, b) in program.blocks.iter().enumerate() {
                    for (ii, inst) in b.insts.iter().enumerate() {
                        let off = inst.machine.offset;
                        if (0x50..=0x150).contains(&off) || (0x1c0..=0x2c0).contains(&off)
                            || (0x300..=0x3c0).contains(&off) || (0x410..=0x500).contains(&off) {
                            println!("IR_DETAIL {off:#05x} B{bi} i{ii} {} {:?}", inst.name(), inst.machine);
                        }
                    }
                }
                for (op, count) in waves { println!("IR_WAVE {} {}", op, count); }
                for (bi,b) in program.blocks.iter().enumerate() {
                    if matches!(b.exit, ir::Exit::Branch { .. }) { println!("IR_BRANCH block={} offset={:#x} insts={} exit={:?}",bi,b.offset,b.insts.len(),b.exit); }
                }
            }
            Err(e) => println!("IR_BUILD_ERROR {e:?}"),
        }
    }
    emit::set_host_max_wave(32);
    emit::set_host_wave64_pair_sync(true);
    match emit::translate(&bytes) {
        Ok(host) => {
            let out = std::path::Path::new(&path).with_file_name(format!("a1bf-current-{mode}.dxil"));
            fs::write(&out, &host.dxil)?;
            println!("HOST_TRANSLATE_OK stage={:?} dxil_bytes={} output={} user_data={:?} samplers={} root_cbvs={} root_srvs={} root_uavs={}",
                host.stage, host.dxil.len(), out.display(), host.user_data, host.samplers.len(), host.root_cbvs.len(), host.root_srvs.len(), host.root_uavs.len());
        },
        Err(e) => println!("HOST_TRANSLATE_ERROR {e:?}"),
    }
    Ok(())
}
