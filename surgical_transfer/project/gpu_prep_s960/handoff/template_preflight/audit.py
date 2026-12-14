"""Verify the S960 direct-control training format against the pinned official serving prompt."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import sys

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEMPLATE = (HERE / 'action_chat.jinja').read_text()
LOCK = json.loads((HERE / 'tokenizer-lock.json').read_text())
LABELS = {'Carry', 'Regrasp', 'Reposition', 'Lower farther', 'Close'}
DEFAULT_PATTERNS = [
    'gpu_prep_s960/pickup/*/messages.jsonl',
    'gpu_prep_s960/live/candidate_messages.jsonl',
    'gpu_prep_s960/reviewed_development/messages.jsonl',
    'gpu_prep_s960/reviewed_development/recovery/messages.jsonl',
    'gpu_prep_s960/ordinary_training_cohort/pending_review/*/messages.jsonl',
    'live_cpu_s960/side_recovery/entry_review/private/runs/*/candidate-messages.jsonl',
    'live_cpu_s960/side_recovery/closure_review/private/runs/*/candidate-messages.jsonl',
    'live_cpu_s960/side_recovery/obstacle_recovery/reviewed/V*/imitation.jsonl',
]
GENERATION_HEADER = '<|turn>model\n<|channel>thought\n<channel|>'


def messages_at(path, line):
    row = json.loads(path.read_text().splitlines()[line-1])
    if path.name == 'steps.jsonl':
        sys.path.insert(0, str(ROOT / 'live_cpu_s960'))
        try:
            from policy_io import request, compact
        finally:
            sys.path.pop(0)
        return request(row['observation']) + [{'role':'assistant', 'content':compact(row['action'])}]
    return row['messages']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_tokens(ids):
    return sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def load_tokenizer(directory):
    for name, checksum in LOCK['sha256'].items():
        require(sha256((directory / name).read_bytes()).hexdigest() == checksum, f'File mismatch: {name}')
    return AutoTokenizer.from_pretrained(str(directory.resolve()), local_files_only=True, trust_remote_code=False)


def action(messages):
    require([m['role'] for m in messages] == ['system', 'user', 'assistant'], 'Invalid roles')
    content = messages[-1]['content']
    if content in LABELS:
        return None
    numbers = json.loads(content)
    require(type(numbers) is list and len(numbers) in (5, 7), 'Expected a five- or seven-control action')
    require(all(type(n) in (int, float) and math.isfinite(n) for n in numbers), 'Non-finite action')
    limits = [1.] * 5 + [math.pi, math.pi/2]
    require(all(abs(n) <= limit for n,limit in zip(numbers,limits)), 'Action outside supported range')
    return len(numbers)


def encode(tokenizer, messages):
    prompt = tokenizer.apply_chat_template(messages[:-1], enable_thinking=False, add_generation_prompt=True)['input_ids']
    full = tokenizer.apply_chat_template(messages, enable_thinking=False, chat_template=TEMPLATE,
                                         return_assistant_tokens_mask=True)
    target = tokenizer.encode(messages[-1]['content'], add_special_tokens=False) + [tokenizer.convert_tokens_to_ids('<turn|>')]
    require(full['input_ids'] == prompt + target, 'Official serving prefix or complete target differs')
    require(full['assistant_masks'] == [0] * len(prompt) + [1] * len(target), 'Assistant mask differs')
    require(tokenizer.decode(target[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            == messages[-1]['content'], 'Action decode differs')
    require(full['input_ids'].count(tokenizer.bos_token_id) == 1, 'BOS duplication')
    return prompt, target


def action_features(tokenizer, messages):
    """Build one unpacked, unpadded precomputed-label record for the selected action contract."""
    require(action(messages) is not None, 'Expected a numeric action')
    prefix, target = encode(tokenizer, messages)
    return {
        'input_ids': prefix + target,
        'attention_mask': [1] * (len(prefix) + len(target)),
        'labels': [-100] * len(prefix) + target,
    }


def check_batch(tokenizer, rows):
    batch = tokenizer.apply_chat_template(rows, enable_thinking=False, chat_template=TEMPLATE, padding=True,
                                          return_assistant_tokens_mask=True)
    pads = 0
    for m, ids, attention, mask in zip(rows, batch['input_ids'], batch['attention_mask'], batch['assistant_masks'], strict=True):
        expected = action_features(tokenizer, m)
        labels = [t if attended and train else -100 for t, attended, train in zip(ids, attention, mask, strict=True)]
        require([t for t, keep in zip(ids,attention) if keep] == expected['input_ids'], 'Padding changed active sequence')
        require([t for t, keep in zip(labels,attention) if keep] == expected['labels'], 'Batch supervised span differs')
        require(all(t == tokenizer.pad_token_id and y == -100 and a == 0 for t,y,a,use in zip(ids,labels,mask,attention)
                    if not use), 'Padding unmasked')
        pads += attention.count(0)
    return pads


def quantile(numbers, q):
    return sorted(numbers)[math.ceil(q * len(numbers))-1]


def audit(tokenizer, paths, output):
    stats = []
    longest = {}
    witnesses = {}
    for path in paths:
        path_id = path.relative_to(ROOT).as_posix()
        prompt_lengths, target_lengths, totals, stock_mismatches = [], [], [], 0
        groups, categorical = Counter(), 0
        with path.open() as source:
            for n, line in enumerate(source, 1):
                m = json.loads(line)['messages']
                size = action(m)
                if size is None:
                    categorical += 1
                    continue
                try:
                    prefix, target = encode(tokenizer, m)
                except ValueError as e:
                    raise ValueError(f'{path_id}:{n}: {e}') from e
                stock = tokenizer.apply_chat_template(m, enable_thinking=False)['input_ids']
                if stock[:len(prefix)] != prefix:
                    stock_mismatches += 1
                groups[str(size)] += 1
                prompt_lengths.append(len(prefix))
                target_lengths.append(len(target))
                total = len(prefix) + len(target)
                totals.append(total)
                rec = dict(path=path_id, line=n, contract=size, prompt_ids_sha256=digest_tokens(prefix),
                           supervised_ids_sha256=digest_tokens(target), prompt_tokens=len(prefix), target_tokens=len(target))
                ob = json.loads(m[1]['content'])
                if size == 5 and path_id == 'gpu_prep_s960/live/candidate_messages.jsonl':
                    if len(ob['history']) in (0, 4):
                        witnesses.setdefault(f'live_history_{len(ob["history"])}', (m,rec))
                if size not in longest or total > longest[size][0]:
                    longest[size] = (total, m, rec)
        summary = dict(path=path_id, sha256=sha256(path.read_bytes()).hexdigest(), action_rows=len(totals),
                       rows_by_action_width=dict(groups), categorical_rows_skipped=categorical,
                       stock_full_template_prefix_mismatches=stock_mismatches)
        if totals:
            summary.update(max_tokens=max(totals), median_tokens=statistics.median(totals), p95_tokens=quantile(totals,.95),
                           max_prompt=max(prompt_lengths), max_target=max(target_lengths), target_tokens=sum(target_lengths),
                           all_tokens=sum(totals), rows_over_2048=sum(x>2048 for x in totals), rows_over_4096=sum(x>4096 for x in totals))
        stats.append(summary)
    for size, (_, m, rec) in longest.items():
        witnesses[f'longest_{size}'] = (m,rec)
    fork = json.loads((ROOT / 'gpu_prep_s960/release_fork/comparison.json').read_text())
    for name, folder in [('open_now', fork['early_source']), ('lower_then_open', 'gpu_prep_s960/release_fork/lower_then_open')]:
        path = ROOT / folder / 'steps.jsonl'
        tick = fork['decision_tick']
        line, = [n for n, row in enumerate(path.read_text().splitlines(), 1) if json.loads(row)['tick'] == tick]
        m = messages_at(path, line)
        prefix, target = encode(tokenizer, m)
        witnesses[name] = (m, dict(path=path.relative_to(ROOT).as_posix(), line=line, contract=action(m),
                                    prompt_ids_sha256=digest_tokens(prefix), supervised_ids_sha256=digest_tokens(target),
                                    prompt_tokens=len(prefix), target_tokens=len(target)))
    require(witnesses['open_now'][0][:2] == witnesses['lower_then_open'][0][:2], 'Release fork prompt changed')
    require(witnesses['open_now'][0][-1] != witnesses['lower_then_open'][0][-1], 'Release fork targets coincide')
    distinct = list({(rec['path'],rec['line']):m for m,rec in witnesses.values()}.values())
    require(len(distinct) >= 2, 'Need two or more live rows to test padding')
    pads = check_batch(tokenizer, distinct)
    require(pads>0,'Mixed batch did not exercise padding')
    report = dict(repository=LOCK['repository'], revision=LOCK['revision'], tokenizer_class=type(tokenizer).__name__,
                  libraries={p:version(p) for p in ('transformers','tokenizers','jinja2')},
                  training_template_sha256=sha256(TEMPLATE.encode()).hexdigest(), padding_side=tokenizer.padding_side,
                  pad_id=tokenizer.pad_token_id, eot_id=tokenizer.convert_tokens_to_ids('<turn|>'),
                  model_turn_ids=tokenizer.encode(GENERATION_HEADER, add_special_tokens=False),
                  verified_pad_positions=pads, datasets=stats,
                  witnesses={name:rec for name,(_,rec) in witnesses.items()})
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(f"{sum(x['action_rows'] for x in stats)} action rows, {sum(x['stock_full_template_prefix_mismatches'] for x in stats)} stock prefix mismatches, {pads} verified pads",flush=True)


def compare_runtime(tokenizer, captures, report):
    """Compare unpacked trainer and server outputs from the same original message row."""
    expected=json.loads(report.read_text())['witnesses']
    seen=set()
    pads = 0
    for line in captures.read_text().splitlines():
        row=json.loads(line)
        name=row['witness']
        require(name in expected and name not in seen,f'Unexpected or repeated witness: {name}')
        info=expected[name]
        m=messages_at(ROOT/info['path'], info['line'])
        prefix,target=encode(tokenizer,m)
        require(digest_tokens(prefix)==info['prompt_ids_sha256'] and digest_tokens(target)==info['supervised_ids_sha256'],
                f'{name}: checked source or tokenizer witness has changed')
        ids,att,labels=row['trainer_input_ids'],row['trainer_attention_mask'],row['trainer_labels']
        require(len(ids)==len(att)==len(labels),f'{name}: inconsistent lengths')
        require(all(x in (0,1) for x in att),f'{name}: invalid attention mask')
        active = sum(att)
        padding = len(att) - active
        require(att in ([0] * padding + [1] * active, [1] * active + [0] * padding),
                f'{name}: noncontiguous active tokens')
        pads += padding
        require([i for i,a in zip(ids,att) if a]==prefix+target,f'{name}: trainer tokens differ')
        require([i for i,a in zip(labels,att) if a]==[-100]*len(prefix)+target,f'{name}: trainer labels differ')
        require(all(y==-100 and i==tokenizer.pad_token_id for i,y,a in zip(ids,labels,att) if not a),f'{name}: padding')
        require(row['server_prefix_ids']==prefix,f'{name}: serving tokens differ')
        pads += att.count(0)
        seen.add(name)
    require(seen==set(expected),f'Missing runtime witnesses: {sorted(set(expected)-seen)}')
    require(pads > 0, 'Capture a mixed-length batch to verify trainer padding')
    require(pads > 0, 'Capture the witnesses together with real padding enabled')
    print(f'All {len(seen)} unpacked trainer / server witnesses match.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tokenizer', type=Path)
    ap.add_argument('--report',type=Path,default=HERE/'report.json')
    ap.add_argument('--runtime-captures',type=Path,help='Compare actual unpacked Halo collator and server witnesses')
    args=ap.parse_args()
    tok=load_tokenizer(args.tokenizer)
    if args.runtime_captures:
        compare_runtime(tok,args.runtime_captures,args.report)
    else:
        paths=sorted({p for pattern in DEFAULT_PATTERNS for p in ROOT.glob(pattern)})
        audit(tok,paths,args.report)
