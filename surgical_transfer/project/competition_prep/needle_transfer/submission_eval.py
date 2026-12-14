"""Score a served checkpoint on the fixed competition starts and compare two paired runs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from competition_prep.final_handoff.worker_exports import panel_assets
from competition_prep.training.study import checkpoint_identity

# Three prospective evaluation seeds, each with four distinct simulator starts.
# These twelve families and their descendants are reserved for the competition score.
SCHEDULE = {seed: tuple(range(seed, seed + 4)) for seed in (7814201, 7814211, 7814221)}
METRICS = ('physical_handoff', 'tip_to_dot_without_regrasp')
PROJECT = Path(__file__).resolve().parents[2]


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def record_reset(layouts_by_reset, layout, fingerprint):
    previous = layouts_by_reset.setdefault(fingerprint, layout)
    if previous != layout:
        raise ValueError(f'Layouts {previous} and {layout} share a reset fingerprint')


def evaluation_assets(make_film=True):
    if make_film:
        assets = panel_assets()
    else:
        files = (
            'needle_transfer/evaluate.py', 'needle_transfer/tip_task.py',
            'needle_transfer/poke.py', 'needle_transfer/criteria.py',
            'needle_transfer/grip_reward.py', 'needle_transfer/grip_reward_v1.py',
            'needle_transfer/stock_episode.py', 'needle/measurements.py',
            'stock_needle_actor/actor.py', 'stock_needle_actor/sensors.py',
            'stock_needle_actor/development.py', 'runtime/files.json',
        )
        assets = {name: sha256((PROJECT/'competition_prep'/name).read_bytes()).hexdigest()
                  for name in files}
        rubric = PROJECT.parent/'surgical_needle_regrasp/paired_grip/rubric.py'
        assets['paired_grip/rubric.py'] = sha256(rubric.read_bytes()).hexdigest()
    assets['submission_eval.py'] = sha256(Path(__file__).read_bytes()).hexdigest()
    return assets


def score_cases(folder, model, endpoint, schedule, identity, *, send=None, make_film=True):
    from . import evaluate, tip_task
    folder.mkdir(parents=True, exist_ok=False)
    protocol = dict(schedule=schedule, assets=evaluation_assets(make_film), model=model,
                    checkpoint=identity, primary=METRICS[0], temperature=0,
                    actions_per_episode=50, make_film=make_film)
    write(folder/'protocol.json', protocol)
    if send is None:
        send = evaluate.actor.http_transport(endpoint)
    rows = []
    layouts_by_reset = {}
    for seed, starts in schedule.items():
        for case, layout in enumerate(starts, 1):
            attempt = folder/f'{seed}-{case}'
            # Preserve a fingerprint even if the model's first action cannot be parsed.
            with evaluate.world(layout) as (_, obs):
                initial = evaluate.layout_hash(obs)
            record_reset(layouts_by_reset, layout, initial)
            try:
                grade = evaluate.run(layout, attempt, model, send, panel='submission', case=case,
                                     make_film=make_film)
            except evaluate.AttemptFailure as error:
                if error.receipt['failure_kind'] != 'model_action':
                    raise
                result = dict.fromkeys(METRICS, False)
                status = 'model_action'
            else:
                if (grade['initial_layout_sha256'] != initial or grade['physics_samples'] != 2400
                        or grade['prompt_sha256'] != sha256(tip_task.PROMPT.encode()).hexdigest()):
                    raise ValueError('Simulator reset, horizon or prompt changed')
                result = {k:grade[k] for k in METRICS}
                status = 'completed'
            rows.append(dict(seed=seed, layout=layout, initial=initial, status=status, **result))
    report = dict(protocol=protocol, attempts=rows, results=totals(rows))
    write(folder/'score.json', report)
    return report


def totals(rows):
    return dict(attempts=len(rows), malformed=sum(r['status']=='model_action' for r in rows),
                **{k:sum(r[k] for r in rows) / len(rows) for k in METRICS})


def compare(base, trained):
    a, b = base['protocol'], trained['protocol']
    if (any(a[k] != b[k] for k in ('schedule','assets','primary','temperature','actions_per_episode'))
            or a.get('make_film', True) != b.get('make_film', True)):
        raise ValueError('Baseline and submitted model used different protocols')
    weights = [{k:v for k,v in p['checkpoint']['files'].items() if k.endswith('.safetensors')}
               for p in (a,b)]
    if not all(weights) or weights[0] == weights[1]:
        raise ValueError('Comparison requires distinct model weights')
    expected = [(seed, layout) for seed, layouts in SCHEDULE.items() for layout in layouts]
    points = []
    for report in (base, trained):
        if [(r['seed'], r['layout']) for r in report['attempts']] != expected:
            raise ValueError('Incomplete or unexpected competition schedule')
        layouts_by_reset = {}
        for row in report['attempts']:
            record_reset(layouts_by_reset, row['layout'], row['initial'])
    for seed in SCHEDULE:
        first, second = ([r for r in report['attempts'] if r['seed']==seed] for report in (base,trained))
        if [r['initial'] for r in first] != [r['initial'] for r in second]:
            raise ValueError('Paired reset fingerprints differ')
        differences = Counter(int(y['physical_handoff'])-int(x['physical_handoff'])
                              for x,y in zip(first,second,strict=True))
        points.append(dict(seed=seed, baseline=totals(first), trained=totals(second),
                           wins=differences[1], losses=differences[-1], ties=differences[0]))
    return dict(metric=METRICS[0], unit='fraction of scheduled starts', repeats=len(points),
                baseline=totals(base['attempts']), trained=totals(trained['attempts']), points=points)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('score')
    run.add_argument('output', type=Path)
    run.add_argument('--model', required=True, type=Path, help='Locally mounted, served checkpoint')
    run.add_argument('--endpoint', required=True)
    run.add_argument('--seed', type=int, choices=SCHEDULE, help='Run one of the three published seed groups')
    pair = sub.add_parser('compare')
    pair.add_argument('base', type=Path)
    pair.add_argument('trained', type=Path)
    args = parser.parse_args()
    if args.command == 'score':
        path = args.model.resolve(strict=True)
        report = score_cases(args.output, str(path), args.endpoint,
                             SCHEDULE if args.seed is None else {args.seed:SCHEDULE[args.seed]},
                             checkpoint_identity(path))
        print(json.dumps(report['results'], indent=2))
    else:
        print(json.dumps(compare(*(json.loads((p/'score.json').read_bytes()) for p in (args.base,args.trained))), indent=2))
