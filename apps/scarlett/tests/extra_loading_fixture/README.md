# Optional DLL integration fixture

This Windows x64 fixture exercises the optional DLL boundary with an authored,
import-free `Guest.exe` that returns zero. It never uses a real game executable.
`ExtraProbe.dll` has no CRT and writes only two boolean values to the dedicated
`SUNWARD_EXTRA_PROBE_MARKER` path from its process-attach DllMain.

Build with MSVC and install through CMake into a new, isolated game directory:

```powershell
cmake -S . -B <isolated-build> -G "Visual Studio 17 2022" -A x64
cmake --build <isolated-build> --config Release
cmake --install <isolated-build> --config Release --component ExtraLoadingFixture --prefix <isolated-game>
python <isolated-game>/run_fixture.py --runtime <fresh-runtime.exe> --game-dir <isolated-game>
```

The harness requires the installed fixture identity file. Each case starts a
fresh runtime process with deliberately stale Hook environment variables.
It checks: no DLL execution without `--execute`; actual DllMain execution with
both stale Hook variables absent; nonfatal selection of a missing DLL; and no
DLL loading when no extra is selected. Each process gets a new marker path.
The harness stops at the first concrete failure, retains bounded test reports
and child logs under the isolated directory's `runs` sibling, and does not
change production source or user game files.

The marker proves environment cleanup when the explicit generic probe loads.
The no-selection case proves the probe remains unloaded; it does not inspect
the environment of a guest that performs no callbacks. This is a loader test,
not validation of real game rendering, Hook frame callbacks, or arbitrary DLLs.
