# Credits

Started as a fork of VIctory (GPL-3.0): https://github.com/Marvisak/VIctory; with work carried over from the forks https://github.com/avatarmanz/VIctory-7900XTX, https://github.com/Belobug/VIctory-Belobug-AMD, https://github.com/DexNom/VIctory, https://github.com/FQY55kai/ZJOU-VICTORY, https://github.com/fxceless/victory-fork, https://github.com/myokex/victory-amd, https://github.com/trustno1-coder/VIctory-NVIDIA.

- GPU read-only UAV range tracking adapted from Mikael Järvinen, [VIctory-NVIDIA commit 62312df](https://github.com/trustno1-coder/VIctory-NVIDIA/commit/62312dfda9bf22433765fdbe040f33b8492f0e36).

## VIctory-NVIDIA selective port

Reviewed Frist6361/VIctory-NVIDIA (GPL-3.0), default branch
[a-publier at db55886](https://github.com/Frist6361/VIctory-NVIDIA/commit/db5588618fd9ed439442b9099fe1896314990090), 2026-11-27.

- [e942896](https://github.com/Frist6361/VIctory-NVIDIA/commit/e942896): RX 9070 XT fixes and HUD, by beloooo and the fork contributors. Adapted the SRV mip-range correction (including 2D arrays), retention of replaced views under VRAM pressure, and the full-chain reserved-resource guard. The optional fixed texture dimension cap is adapted to ScarlettPort's held-only layout rules; no default reduction of texture quality.
- [9576c45](https://github.com/Frist6361/VIctory-NVIDIA/commit/9576c45f1d551be0cfde154da027707658ce031e): elapsed-time default for the indirect-light stand-in. Adapted to ScarlettPort's existing A/B switch and validated parser.

- [5d6bd84](https://github.com/Frist6361/VIctory-NVIDIA/commit/5d6bd841826388738b3677a610fe07dda2483e25): submission-time title texture uploads, by beloooo. Adapted into an opt-in flight-owned immutable prelude with bounded upload storage and retained resources.

The source is credited here because these are manual ports into the modular
ScarlettPort tree, not wholesale cherry-picks. See
[the review and compatibility notes](../docs/rendering/victory-nvidia-port-review.md).
