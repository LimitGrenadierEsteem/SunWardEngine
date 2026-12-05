fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let version = env!("CARGO_PKG_VERSION");
    let mut res = winresource::WindowsResource::new();
    res.set("ProductName", "Sunward PC")
        .set("FileDescription", "Sunward Monitor")
        .set("InternalName", "SunwardMonitor")
        .set("OriginalFilename", "SunwardMonitor.exe")
        .set("FileVersion", version)
        .set("ProductVersion", version);
    res.compile_for("SunwardMonitor")
        .expect("monitor Windows resource");
}
