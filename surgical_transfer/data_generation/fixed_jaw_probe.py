"""Training-only physics check of one-channel changes with fixed jaw timing."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

from surgical_transfer.autonomous import codec, teacher
from surgical_transfer.autonomous.surgeon_rubric import score_surgeon_episode
from competition_prep.needle_transfer.stock_episode import world
from competition_prep.needle_transfer.grip_reward import GripGrade

WORK = Path('/content/v12_1_work')
SEEDS = list(range(9261001, 9261025))


def rollout(seed, pitch, actions=None):
    grade = GripGrade()
    targets = {}
    sequence = []
    with world(seed) as (env, obs):
        for i in range(codec.EPISODE_STEPS):
            if actions is None:
                raw, _, _, _ = teacher.compute_expert_action_handoff_v3(
                    env, obs, i, targets, pitch_ins=pitch)
                command = codec.quantize_native_action(raw)
            else:
                command = actions[i]
            sequence.append(command)
            obs, _, _, _ = grade.step(env, obs, codec.dequantize_tick_action(command))
    result = grade.result()
    scores = score_surgeon_episode(result)
    metrics = scores['settled']
    away = round(metrics['away_deg'], 2) if metrics else None
    keep = result['physical_handoff'] and not scores['structural_failures'] and not scores['regrasp_phases']
    return sequence, dict(handoff=bool(result['physical_handoff']), keep=bool(keep), away=away)


def check(seed):
    for pitch in [72, 76, 68, 80]:
        actions, initial = rollout(seed, pitch)
        if initial['keep'] and initial['away'] is not None and 3 <= initial['away'] <= 22:
            break
    else:
        return {'seed': seed, 'skipped': True}
    clamp = next(i for i, a in enumerate(actions) if a[9] == -1)
    record = dict(seed=seed, pitch=pitch, clamp=clamp+1, original=initial, variants={})
    _, replay = rollout(seed, pitch, actions)
    assert replay == initial
    for channel, deltas in [(7, [-80, -40, 40, 80]), (8, [-800, -400, 400]), (5, [-80, 80]), (6, [-80, 80])]:
        for delta in deltas:
            modified = [a.copy() for a in actions]
            modified[clamp-1][channel] += delta
            if abs(modified[clamp-1][channel]) > 1000:
                continue
            _, outcome = rollout(seed, pitch, modified)
            record['variants'][f'{channel}/{delta}'] = outcome
    return record


if __name__ == '__main__':
    teacher.reject_overlapping_seeds(SEEDS, WORK / 'sim_stage/project')
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(check, SEEDS))
    (WORK / 'logs/fixed_jaw_probe.json').write_text(json.dumps(results, indent=2))
    counts = Counter()
    for r in results:
        for variant, o in r.get('variants', {}).items():
            kind = 'keep' if o['keep'] else ('foul' if o['handoff'] else 'miss')
            counts[variant, kind] += 1
    print('tested',sum('original' in r for r in results),'of',len(results))
    for v in sorted({k[0] for k in counts}):
        print(v,'keep/foul/miss',*[counts[v, k] for k in ['keep','foul','miss']])

