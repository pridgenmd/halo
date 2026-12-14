"""Build matched preference examples from fresh training-only simulator seeds.

An expert trajectory and its replay use identical 50-step commands except
for one receiver coordinate just before closure. Both branches must complete
the handoff. Record the same two images and the same visual targets for each.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from fixed_jaw_probe import WORK, codec, teacher, world, GripGrade, rollout
from surgical_transfer.autonomous.stereo_sensors import observe_dual_view
from surgical_transfer.autonomous.surgeon_rubric import score_surgeon_episode


def sample(seed):
    rng = random.Random(seed)
    # Vary state before the supervised decision so the correct adjustment
    # includes small nonzero displacements, even for nominal captures.
    offset = rng.choice([-100, -60, -30, 0, 0, 30, 60, 100])
    for pitch in [72, 76, 68, 80]:
        grade = GripGrade()
        targets = {}
        actions = []
        with world(seed) as (env, obs):
            for i in range(codec.EPISODE_STEPS):
                raw, _, _, phase = teacher.compute_expert_action_handoff_v3(
                    env, obs, i, targets, pitch_ins=pitch)
                command = codec.quantize_native_action(raw)
                if i in (9, 11) and phase in ('present_smooth','receiver_pre_insert','receiver_insert'):
                    command[7] = min(1000, max(-1000, command[7]+offset))
                actions.append(command)
                obs, _, _, _ = grade.step(env, obs, codec.dequantize_tick_action(command))
        res = grade.result()
        scores = score_surgeon_episode(res)
        valid, metrics = teacher.is_high_margin_keep_outcome(res, scores)
        if valid:
            break
    else:
        return []
    clamp = next(i for i, a in enumerate(actions) if a[9] == -1)
    changed = clamp - 1
    start = changed - changed % 2
    if not 10 <= start <= 22:
        return []
    # Exact replay also checks that controller-only state never enters the prompt.
    grade = GripGrade()
    with world(seed) as (env, obs):
        for i, command in enumerate(actions):
            if i == start:
                images, state = observe_dual_view(env, start+1, stereo_v3=True)
                vision = teacher._handoff_v3_vision(env, state, pitch_ins=pitch)
                prompt = [
                    dict(role='system', content=codec.system_prompt_for_state(state, stereo=True, stereo_v3=True)),
                    dict(role='user', content=codec.build_observation_text(state, stereo_v3=True)),
                ]
            obs, _, _, _ = grade.step(env, obs, codec.dequantize_tick_action(command))
    replay = grade.result()
    ok, compared = teacher.is_high_margin_keep_outcome(replay, score_surgeon_episode(replay))
    if not ok or compared != metrics:
        raise RuntimeError(f'Replay diverged on {seed}')

    def target(sequence):
        chunk = [codec.dequantize_tick_action(a) for a in sequence[start:start+5]]
        return [dict(role='assistant', content=codec.encode_assistant_target(vision, chunk))]

    variants = [(7, 40), (7, -40), (7, 80), (7, -80), (5, -80), (5, 80),
                (8, -400), (8, 400), (8, -800)]
    rng.shuffle(variants)
    # Include a missed correction if the teacher made a nontrivial one.
    if 20 <= abs(actions[changed][7]) <= 140:
        variants.insert(0, (7, -actions[changed][7]))
    rows = []
    used = set()
    for channel, delta in variants:
        if channel in used:
            continue
        alternative = [a.copy() for a in actions]
        alternative[changed][channel] += delta
        if abs(alternative[changed][channel]) > 1000:
            continue
        _, outcome = rollout(seed, pitch, alternative)
        if not outcome['handoff'] or outcome['keep'] or outcome['away'] is None:
            continue
        if -5 <= outcome['away'] <= 30:
            continue
        used.add(channel)
        direction = 'heelward' if outcome['away'] < -5 else 'overrotated'
        kind = f'fixed_jaw_{direction}_{channel}'
        row = dict(seed=seed, step=start+1, fork_kind=kind, prompt=prompt,
                   chosen=target(actions), rejected=target(alternative), images=images)
        audit = dict(seed=seed, step=start+1, fork_kind=kind, changed_step=changed+1,
                     pitch=pitch, offset=offset, delta=delta, chosen=metrics, rejected=outcome)
        rows.append((row, audit))
        if len(rows) == 2:
            break
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=640)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    seeds = list(range(9262001, 9262001+args.count))
    teacher.reject_overlapping_seeds(seeds, WORK/'sim_stage/project')
    output = WORK / 'datasets' / f'fixed_jaw_{args.count}'
    output.mkdir(exist_ok=False)
    counts = Counter()
    from datasets import Dataset, load_from_disk
    original = load_from_disk(str(WORK/'datasets/v12_3_stage3_smpo_arrow'))
    assert not set(seeds).intersection(set(original['train']['seed']) | set(original['validation']['seed']))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (output/'audit.jsonl').open('x') as log:
        for i, pairs in enumerate(pool.map(sample,seeds),1):
            for row, audit in pairs:
                rows.append(row)
                counts[row['fork_kind']] += 1
                log.write(json.dumps(audit)+'\n')
            if i % 32 == 0:
                print(i, len(rows), dict(counts), flush=True)
                log.flush()
    if not rows:
        raise RuntimeError('No matched forks')
    dataset = Dataset.from_list(rows,features=original['train'].features)
    dataset.save_to_disk(str(output/'pairs'))
    print('DONE',len(dataset),len(set(dataset['seed'])),dict(counts))

