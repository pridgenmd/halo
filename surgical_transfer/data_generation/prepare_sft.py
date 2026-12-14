import json
from pathlib import Path
import argparse
from datasets import Dataset, DatasetDict, Features, Image as ImageFeature, Sequence, Value, concatenate_datasets

cli = argparse.ArgumentParser()
cli.add_argument('--shards', type=Path, required=True)
cli.add_argument('--output', type=Path, required=True)
args = cli.parse_args()
shards_dir = args.shards.resolve(strict=True)
sft_features = Features({
    "prompt": [{"role": Value("string"), "content": Value("string")}],
    "images": Sequence(ImageFeature()),
    "seed": Value("int64"),
    "mode": Value("string"),
    "step": Value("int64"),
})

train_files = sorted(shards_dir.glob("*/sft_train_*.parquet"))
val_files = sorted(shards_dir.glob("*/sft_validation_*.parquet"))
assert train_files and val_files, f"Missing parquet shards: train={len(train_files)} val={len(val_files)}"

train_ds = concatenate_datasets([Dataset.from_parquet(str(f)).cast(sft_features) for f in train_files]).shuffle(seed=421)
val_ds = concatenate_datasets([Dataset.from_parquet(str(f)).cast(sft_features) for f in val_files])

train_seeds = set(train_ds["seed"])
val_seeds = set(val_ds["seed"])
assert len(train_seeds & val_seeds) == 0, "Train/val seed overlap!"
assert len(train_ds) == 17209, f"Expected 17209 train rows, got {len(train_ds)}"
assert len(train_seeds) == 1200, f"Expected 1200 unique train episodes, got {len(train_seeds)}"
assert len(val_seeds) == 36, f"Expected 36 unique val episodes, got {len(val_seeds)}"

# Audit 0 clock leaks and 100% valid v12.1 payload/targets + spot-check & count images
clock_leaks = 0
missing_flags = 0
bad_image_counts = 0
for split_name, ds in (("train", train_ds), ("validation", val_ds)):
    # Decode prompt column only first for fast full scan of all 17k+ rows
    prompts = ds["prompt"]
    for idx, conv in enumerate(prompts):
        user_txt = conv[1]["content"]
        asst_txt = conv[2]["content"]
        if '"step":' in user_txt or '"remaining_steps":' in user_txt:
            clock_leaks += 1
        if '"donor_ready":' not in asst_txt or '"bilateral_clamp_ready":' not in asst_txt:
            missing_flags += 1
    # Verify every row has 2 non-empty image byte blobs using raw arrow table (fast + complete!)
    img_col = ds.data.column("images")
    for idx in range(len(ds)):
        entry = img_col[idx].as_py()
        if not isinstance(entry, list) or len(entry) != 2:
            bad_image_counts += 1
        else:
            for im in entry:
                b = im.get("bytes") if isinstance(im, dict) else None
                if not b or len(b) < 1000:
                    bad_image_counts += 1
    # PIL decode spot-check across 20 evenly spaced rows per split
    for idx in range(0, len(ds), max(1, len(ds) // 20)):
        imgs = ds[idx]["images"]
        assert len(imgs) == 2 and all(im.size == (640, 480) for im in imgs), f"Bad PIL image at {split_name}[{idx}]"

assert clock_leaks == 0, f"FOUND {clock_leaks} clock leaks!"
assert missing_flags == 0, f"FOUND {missing_flags} rows missing donor_ready/bilateral_clamp_ready!"
assert bad_image_counts == 0, f"FOUND {bad_image_counts} invalid image blobs!"

out_dir = args.output.resolve()
if out_dir.exists(): raise FileExistsError(out_dir)
DatasetDict({"train": train_ds, "validation": val_ds}).save_to_disk(str(out_dir))
meta = {
    "train_rows": len(train_ds),
    "val_rows": len(val_ds),
    "train_unique_seeds": len(train_seeds),
    "val_unique_seeds": len(val_seeds),
    "clock_leaks": clock_leaks,
    "missing_flags": missing_flags,
    "bad_image_counts": bad_image_counts,
    "train_files": [str(f.relative_to(shards_dir)) for f in train_files],
    "val_files": [str(f.relative_to(shards_dir)) for f in val_files],
}
(out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("[data] Verified & assembled v12.1 SFT Arrow dataset:", json.dumps(meta, indent=2), flush=True)
