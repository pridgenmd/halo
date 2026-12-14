# Simulator startup on Halo 1.3.0

Run from the checkout root with the Hopper image's Python active. No image rebuild, restart, private mount or system installation is required by the launcher. Use the same writable scratch directory outside the checkout across commands. See [REPRODUCTION.md](REPRODUCTION.md) for weight locations and disk requirements.

```bash
export HALO_TRANSFER_CACHE="${HALO_TRANSFER_CACHE:-$HOME/.cache/halo-transfer}"
bash surgical_transfer/run_frozen.sh preflight
```

This checks only the D1 development reset and image length. The manifest's single-model command runs the same startup automatically. Set MODEL to base or trained and SEED to the first integer in a four-layout group. No separate preflight is necessary.

```bash
bash surgical_transfer/run_frozen.sh score --model "$MODEL" --seed "$SEED"
```

## What the launcher does

1. Verify the freeze and evaluator files. Disable implicit Hub credentials and the legacy setup fallback in the frozen judge. Use run_frozen.sh for all supported measurements.
2. Check all 24 versions in [simulator-pins.txt](simulator-pins.txt). Reuse an exact environment or a verified scratch installation. Stop on a version conflict. The pinned Hopper 1.3.0 image provides contourpy 1.3.3, cycler 0.12.1, fonttools 4.62.1 and kiwisolver 1.5.0. The cold path expects Linux x86-64, CPython 3.12 with headers, GCC/G++, NumPy 2.4.6 and at least 4 GiB free for the build.
3. Fetch only the missing packages and build tools from the exact public PyPI URLs in [artifacts.json](startup/artifacts.json). Check each SHA-256 before use. The full set has 18 runtime wheels, two source distributions and three build tools. Build Gym 0.26.2 and PyBullet 3.2.7 locally with the image's NumPy headers. Run the pinned pip in scratch with index access and dependency resolution disabled. The scratch tools are pip 25.0.1, setuptools 80.9.0 and wheel 0.45.1. Only the simulator packages go on the scoring subprocess's Python path.
4. Verify the installed distributions and save a receipt with the environment, build outputs and individually hashed files. Use a lock and an atomic rename to publish the completed cache locally. Subsequent runs check the receipt and tree. If the check fails, preserve the old cache for inspection and select a fresh scratch directory.
5. Stage only the required files from the pinned [SurRoL source](https://github.com/med-air/SurRoL/tree/a903fa6de40b41e1cad12ddd2d4a6758ec78e817) and verify each digest. Pass this local directory to the frozen judge. Its development preflight checks imports, NumPy-enabled PyBullet, reset digest `32736be7bf958d6ab144223894ac6c46e3823273c09ef352b82289091750b766`, an 11,046-byte image and zero reserved attempts. A mismatch stops before scoring. Never relax this gate.
6. Resolve and verify the requested weights. The paired and single-model entry points run the frozen judge with Hub and Transformers offline and explicit local paths. Standard error reports startup time separately. Model outputs and scores follow the original protocol.

## Time budget and evidence

The [post-training guide](https://whitecircle.notion.site/p/Post-training-426c3dbe9790812fb3bdc4af48a98549) permits documented runtime patches and downloads without restarting or rebuilding the image. An [administrator clarified startup installs](https://discord.com/channels/1358799299605037277/1576290810079739924/1577425541210968168) for simulator dependencies. Count all setup against the 30-minute limit outside evaluation and retraining. Include downloads, builds, verification, both adapter merges and repeated invocation overhead. Reuse the same Hub and scratch caches for both models and all three seeds.

The original H100 pair used `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. That image lacked pybullet, pybullet_data, gym, roboticstoolbox and cv2. A separate environment supplied the 23 supplemental packages. The recorded 37.97 minutes cover the underlying judge with local weights, including identity checks, loading and scoring. They exclude cold downloads, reconstruction and provisioning. The historical merge log spans about 106 seconds from the first streaming merge message to saving the second model. That interval excludes some verification.

A clean native verification on one Scaleway H100 PCIe inside the pinned Hopper 1.3.0 container (`public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`) with empty `HF_HOME` and `HALO_TRANSFER_CACHE` and local adapters completed `run_frozen.sh prepare` in **397.99 seconds (6.63 minutes)**: 26.5 s for cold simulator provisioning (23 public files verified, Gym and PyBullet built from source, 20 supplemental distributions installed), 39.65 s cumulative through SurRoL staging and D1 preflight, unauthenticated download of pinned `google/gemma-4-26B-A4B-it`, both sequential streaming merges, and SHA-256 verification of all frozen base and trained weights (`49G` in `HF_HOME`, `49G` in `HALO_TRANSFER_CACHE`). A subsequent warm invocation `run_frozen.sh score --model trained --development` verified the simulator cache in 1.0 s, completed preflight in 12.14 s, resolved weights in 42.45 s, and ran native GPU inference on D1 (50/50 valid commands, 245.19 s scoring elapsed, 325 s wall). The public adapter bundle (`brian257/gemma4-surgical-needle-handoff` at revision `d44796999c3162e99defacdd04965019d35d6dbe`, 163 MB) was later fetched through the wrapper's own download path with no credentials and an empty cache, and all four files matched `freeze.json`. That check ran on a laptop without a GPU. The timed H100 run above used local adapters.

## Optional offline inputs

For offline use, prepare the verified caches in advance or supply the original archives by filename in HALO_SIM_ARCHIVES. Set SURROL_SOURCE to the mirror containing LICENSE and surrol. If a compatible read-only environment is available, this optional layout also works.

```bash
export SURROL_SOURCE=/opt/surgical-sim/surrol_upstream
export PYTHONPATH="/opt/surgical-sim/simulation:${PYTHONPATH:-}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 bash surgical_transfer/run_frozen.sh preflight
```

Supply local snapshots or complete caches for offline model execution. No raw meshes, binary packages or private source mounts are shipped with the checkout.
