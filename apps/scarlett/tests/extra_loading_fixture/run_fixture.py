"""Run only the authored Guest.exe fixture, never a real game executable."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

IDENTITY = {
    "fixture": "sunward-extra-loading-v1",
    "guest": "Guest.exe",
    "probe": "extra/ExtraProbe.dll",
}
EXPECTED_MARKER = "hook_env_absent=1\nhook_path_env_absent=1\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--game-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--timeout", type=float, default=45.0)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The integration fixture runs on Windows x64")
    runtime = args.runtime.resolve(strict=True)
    game = args.game_dir.resolve(strict=True)
    assert runtime.is_file(), "Runtime artifact is missing"
    assert json.loads((game / "fixture.json").read_text(encoding="utf-8-sig")) == IDENTITY, \
        "Refusing to run a directory that is not this authored fixture"
    guest = (game / IDENTITY["guest"]).resolve(strict=True)
    probe = (game / IDENTITY["probe"]).resolve(strict=True)
    assert guest.parent == game and guest.name == "Guest.exe"
    assert probe.parent == game / "extra" and probe.name == "ExtraProbe.dll"
    missing = game / "extra" / "MissingProbe.dll"
    assert not missing.exists(), "Missing-DLL fixture path must not exist"

    run_root = game.parent / "runs" / uuid.uuid4().hex
    run_root.mkdir(parents=True, exist_ok=False)
    report_path = run_root / "result.json"
    base_env = {key: value for key, value in os.environ.items()
                if not key.upper().startswith(("SUNWARD_", "SCARLETT_", "XCL_"))}
    base_env["SUNWARD_SCRIPT_HOOK"] = "1"
    base_env["SUNWARD_SCRIPT_HOOK_DLL"] = str(probe)
    version = subprocess.run([str(runtime), "--version"], cwd=game,
                             env=base_env, capture_output=True, timeout=args.timeout)
    report = {"fixture": IDENTITY["fixture"], "runtime": str(runtime),
              "runtime_version_exit": version.returncode,
              "runtime_version": version.stdout.decode("utf-8", "replace").strip(),
              "cases": [], "passed": False}
    print("RUNTIME_VERSION " + json.dumps({"exit": version.returncode,
                                           "version": report["runtime_version"]}), flush=True)
    if version.returncode != 0:
        report["error"] = "Runtime --version failed"
        report["stderr_tail"] = version.stderr.decode("utf-8", "replace")[-2000:]
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("INTEGRATION_REPORT " + str(report_path), flush=True)
        return 1

    cases = [
        ("map_only", False, probe, False),
        ("execute_probe", True, probe, True),
        ("execute_missing", True, missing, False),
        ("execute_unselected", True, None, False),
    ]
    for name, execute, selected, marker_expected in cases:
        marker = run_root / (name + ".marker")
        assert not marker.exists(), "Marker must be new for every process"
        env = dict(base_env)
        env["SUNWARD_EXTRA_PROBE_MARKER"] = str(marker)
        command = [str(runtime), "run", str(guest)]
        if execute:
            command.append("--execute")
        if selected is not None:
            command.extend(["--extra-library", str(selected)])
        start = time.monotonic()
        timed_out = False
        process = subprocess.Popen(command, cwd=game, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            stdout, stderr = process.communicate(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()  # Only this owned fixture process; no other processes are touched.
            stdout, stderr = process.communicate(timeout=10)
        (run_root / (name + ".stdout.txt")).write_bytes(stdout)
        (run_root / (name + ".stderr.txt")).write_bytes(stderr)
        marker_present = marker.is_file()
        marker_matches = marker_present and marker.read_text(encoding="ascii") == EXPECTED_MARKER
        passed = (not timed_out and process.returncode == 0
                  and marker_present == marker_expected
                  and (not marker_expected or marker_matches))
        row = {"name": name, "execute": execute, "exit": process.returncode,
               "timed_out": timed_out, "elapsed_seconds": round(time.monotonic() - start, 3),
               "marker_present": marker_present, "marker_expected": marker_expected,
               "cleared_hook_environment_observed": marker_matches if marker_expected else None,
               "passed": passed}
        report["cases"].append(row)
        print("INTEGRATION_CASE " + json.dumps(row), flush=True)
        if not passed:
            report["stdout_tail"] = stdout.decode("utf-8", "replace")[-2000:]
            report["stderr_tail"] = stderr.decode("utf-8", "replace")[-2000:]
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print("INTEGRATION_FAILURE " + json.dumps({"stdout_tail": report["stdout_tail"],
                                                       "stderr_tail": report["stderr_tail"]}), flush=True)
            print("INTEGRATION_REPORT " + str(report_path), flush=True)
            return 1

    report["passed"] = True
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("INTEGRATION_PASS 4/4; isolated authored guest only", flush=True)
    print("INTEGRATION_REPORT " + str(report_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
