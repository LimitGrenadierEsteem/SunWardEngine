#[cfg(all(windows, feature = "diagnostics"))]
fn main() -> anyhow::Result<()> {
    use clap::Parser;
    use std::path::PathBuf;
    #[derive(Parser)]
    #[command(
        name = "SunwardBenchmark",
        version = "12.3.0",
        about = "Game-independent D3D12 frame replay benchmark"
    )]
    struct Args {
        capture: PathBuf,
        #[arg(long, default_value_t = 60)]
        duration: u32,
        #[arg(long, default_value_t = 5)]
        warmup: u32,
        #[arg(long)]
        vsync: bool,
        #[arg(long)]
        debug: bool,
        /// Explicit DXGI adapter index; otherwise prefer the recorded adapter.
        #[arg(long)]
        adapter: Option<u32>,
        /// Fail if the final image differs from the recorded bytes.
        #[arg(long)]
        require_exact: bool,
        #[arg(long, default_value = "benchmark.csv")]
        csv: PathBuf,
    }
    let a = Args::parse();
    scarlett_hle::replay::play::benchmark::run(
        &a.capture,
        a.duration,
        a.warmup,
        a.vsync,
        a.debug,
        a.adapter,
        a.require_exact,
        &a.csv,
    )
}
#[cfg(not(all(windows, feature = "diagnostics")))]
fn main() {
    eprintln!("Windows diagnostics build required");
    std::process::exit(2);
}
