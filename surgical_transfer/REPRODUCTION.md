# Reproducing the needle handoff experiment

Use a clean checkout of Halo 1.3.0 at 2ffbfc15639dc288163214618e17a2e76d63c1fa with the accompanying competition and surgical_transfer files. Run these commands from the checkout root. The launcher automatically stages missing simulator packages in scratch. See [ENVIRONMENT.md](ENVIRONMENT.md) for the public source pins, cache validation, optional offline inputs and time budget. The measured pair used local weights and the underlying judge. The outer wrapper below is a portable entry point for that judge.

## Quick start

Activate the original Hopper environment. Keep the checkout read-only and point the two caches to fast persistent scratch shared by all invocations. With empty caches allow at least 165 GiB free on the shared volume. If using an unpublished adapter bundle, export ADAPTER_ROOT before launching.

```bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HALO_TRANSFER_CACHE="${HALO_TRANSFER_CACHE:-$HOME/.cache/halo-transfer}"
bash surgical_transfer/run_frozen.sh preflight
```

The optional command below checks D1, resolves both models and verifies their frozen file identities. It may download the full model and perform both merges. It produces a JSON receipt with elapsed seconds and zero reserved attempts. It never performs model inference. The scoring command already handles preparation, so skip this extra check if the setup budget is tight.

```bash
bash surgical_transfer/run_frozen.sh prepare
```

For single-model scoring set MODEL to base or trained and supply an integer SEED. Preserve the same caches. The command evaluates four starts and writes to a fresh output directory. Standard error reports preparation time.

```bash
bash surgical_transfer/run_frozen.sh score --model "$MODEL" --seed "$SEED"
```

## Resources

The frozen base is google/gemma-4-26B-A4B-it at 4d7ae4984b7db7de8f8457170b3f1a419ee76d52. A local adapter bundle has sft and preference subdirectories, each containing adapter_config.json and adapter_model.safetensors. Keep the configs unchanged. The second adapter refers to the merged supervised parent. The streaming merger relocates that pointer in a temporary copy.

The manifest holds a public checkpoint URL ending in /tree/ and a full revision, so the wrapper fetches those four files without credentials. To use a local copy instead, set ADAPTER_ROOT to the extracted adapter bundle. It requests the complete pinned original snapshot because the offline Halo merger needs its metadata. For local access to prebuilt models instead, set BASE_WEIGHTS and TRAINED_WEIGHTS to the two full local snapshots. Each is checked against freeze.json.

Set HALO_TRANSFER_CACHE to a writable directory outside the checkout. Use the same directory across invocations. Allow 4 GiB for simulator staging and space for adapter downloads. Before rebuilding, budget roughly 50 GiB for the original snapshot plus 105 GiB of working space for the two-stage merge on the cache filesystem. The wrapper checks the working space after fetching the original. It publishes the verified candidate to its local cache atomically and drops its temporary parent. Later runs recheck the same candidate. Use a separate fresh directory for each score output. Large downloads, model reconstruction and setup are outside the recorded 37.97 minutes.

For an optional offline source, set SURROL_SOURCE to an existing read-only mirror rooted at the folder containing LICENSE and surrol. An existing /opt/surgical-sim/surrol_upstream mount also works. With network access and no mount, the setup portion of the wrapper fetches the pinned source archive once and checks every selected file before caching it. With offline flags it requires a mount or the verified local cache. Raw meshes are absent from this checkout. The judge always receives an explicit local source path.

## Development and scoring

The optional check-adapters command requires ADAPTER_ROOT. The preflight command checks the simulator and D1 without inference. The final command loads the trained model and runs development inference.

```bash
bash surgical_transfer/run_frozen.sh check-adapters
bash surgical_transfer/run_frozen.sh preflight
bash surgical_transfer/run_frozen.sh score --model trained --development
```

For the matched pair on the declared schedule, use the following command.

```bash
bash surgical_transfer/run_frozen.sh pair
```

The pair command opens all three declared groups. Never use a protected measurement as a smoke test or rerun a failed start. The measured values are preserved in measured.json. Check raw paired evidence, when available, with `python3 -B surgical_transfer/results.py collect "$PAIR" "$NEW_JSON"`. The primary metric is predicted Keep per scheduled start, including invalid actions. Hardware, group scores and timing belong to the original comparison only. The separate prospective surgeon review is described in the writeup.

## Training from the archived inputs

DATA_ROOT names an extracted training bundle with shards, datasets and matched_grip_audit.jsonl at its root. TRAIN_WORK must name a new directory outside the checkout and data bundle. With PyArrow 24.0.0 and NumPy available, validate the inputs, then emit the relocated configs and commands without launching training.

```bash
python3 -B surgical_transfer/audit_dataset.py "$DATA_ROOT"
python3 -B surgical_transfer/train_portable.py --data "$DATA_ROOT" --out "$PLAN_WORK"
```

Use a fresh TRAIN_WORK for the actual two-stage job. PLAN_WORK and TRAIN_WORK must be different unused paths.

```bash
python3 -B surgical_transfer/train_portable.py --data "$DATA_ROOT" --out "$TRAIN_WORK" --train
```

The launcher verifies both original YAML hashes and all selected dataset inputs. Only dataset, output and intermediate model locations change. The recorded configs retain their historical paths for exact provenance. The launcher reconstructs the supervised input from sorted Parquet shards, shuffles the training split at seed 421 and leaves validation in order. Training runs on one worker with logging disabled.

1. The original supervised command ran scripts/training/sft.py with configs/sft_v12_1.yaml. The job used 17,209 training and 566 validation rows, seed 421 and 1.2 epochs. It updated language and vision. Use checkpoint-1292.
2. Merge that adapter with the exact base using scripts/after_training/merge_peft_adapters.py in streaming mode. Restore the processor and tokenizer files from the pinned original model.
3. The original preference command ran scripts/training/preference/smpo.py with configs/stage3c_smpo.yaml and the merged supervised parent. The 1,378 training pairs include 677 drop-prevention examples, 108 deduplicated on-policy corrections and 593 matched grip pairs. Validation has 83 pairs. The seed is 423. Use checkpoint-55 of the 165-step schedule. Shortening the training schedule changes the learning rate. The preference adapter targeted attention projections. All 356 vision tensors matched the supervised parent.
4. For the trained policy, merge checkpoint-55 into that run's supervised parent and restore the same processor files. The adapter bundle and rebuild.py serve exact reconstruction of the archived weights. Fresh stochastic training is a separate test and may yield different files.

The data_generation folder records the original construction logic. Historical mining programs require intermediate trajectories and their original scratch layout. They are unnecessary to train on the provided complete input bundle. The teacher used simulator state offline during generation. No teacher modifies the evaluated control actions.
