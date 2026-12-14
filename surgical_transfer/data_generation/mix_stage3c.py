"""Rebuild the Stage 3c SMPO mix from two private Arrow datasets, under the original seed exclusions."""
from collections import Counter
import json
from pathlib import Path
from datasets import DatasetDict, concatenate_datasets, load_from_disk
from surgical_transfer.autonomous.teacher import reject_overlapping_seeds

work = Path('/content/v12_1_work')
root = work / 'datasets'
original = load_from_disk(str(root/'v12_3_stage3_smpo_arrow'))
matched = load_from_disk(str(root/'fixed_jaw_640/pairs'))
out = root/'v12_3_stage3c_smpo_arrow'
out.mkdir(exist_ok=False)
# Split entire layouts before combining any rows. Keep the previous validation partition intact.
holdout = set(sorted(set(matched['seed']))[-17:])
train_indices = [i for i, seed in enumerate(matched['seed']) if seed not in holdout]
valid_indices = [i for i, seed in enumerate(matched['seed']) if seed in holdout]
drops = []
corrections = []
seen = set()
for i, row in enumerate(original['train'].remove_columns('images')):
    kind = row['fork_kind']
    if not any(label in kind for label in ('heelward', 'grip_foul', 'rotational_foul')):
        drops.append(i)
    elif kind.startswith('onpolicy'):
        key = (row['seed'], row['step'], row['chosen'][0]['content'], row['rejected'][0]['content'])
        if key not in seen:
            corrections.append(i)
            seen.add(key)
assert len(drops) == 677
ds = DatasetDict({
    'train': concatenate_datasets([original['train'].select(drops + corrections), matched.select(train_indices)]).shuffle(seed=424),
    'validation': concatenate_datasets([original['validation'], matched.select(valid_indices)]),
})
train_seeds = set(ds['train']['seed'])
val_seeds = set(ds['validation']['seed'])
reject_overlapping_seeds(train_seeds | val_seeds, work/'sim_stage/project')
assert train_seeds.isdisjoint(val_seeds)
for part in ds.values():
    for prompt in part['prompt']:
        payload = json.loads(prompt[1]['content'])
        assert not {'step', 'remaining_steps', 'seed'}.intersection(payload)
        assert payload['task'] == 'needle-handoff-carry-stereo-v3'
meta = dict(train_pairs=len(ds['train']), validation_pairs=len(ds['validation']),
            drop_pairs=len(drops), onpolicy_corrections=len(corrections),
            matched_grip_pairs=len(train_indices), train_seeds=len(train_seeds),
            validation_seeds=len(val_seeds), matched_validation_seeds=sorted(holdout),
            train_kinds=dict(Counter(ds['train']['fork_kind'])))
ds.save_to_disk(str(out))
(out/'dataset_meta.json').write_text(json.dumps(meta, indent=2)+'\n')
print(json.dumps(meta))
