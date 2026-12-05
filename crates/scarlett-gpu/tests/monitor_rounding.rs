// Standalone CPU-only tests for monitor layout and rounded presentation.
// Compile directly with rustc --test; no GPU device, game, ASI or input events.
#[path = "../src/host/panel/presentation.rs"]
mod presentation;

#[path = "support/monitor_rounding_fixture.rs"]
mod fixture;
