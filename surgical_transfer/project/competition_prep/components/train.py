"""Prepare matched component SFT jobs, run Halo, and verify actual exposure per rank."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

from .stage import HERE, STAGES, digest, read
from competition_prep.training.recipes import configs, write
from competition_prep.training.study import checkpoint_identity, new_plan

DATA = HERE/'data'
COORDINATED = HERE/'block-control-review/coordinated-layouts/operator'


def stage_manifest(stage):
    return (COORDINATED if stage == 'no-exchange' else DATA) / 'manifest.json'


def coordinated_inputs():
    manifest = json.loads((COORDINATED/'manifest.json').read_bytes())
    path = COORDINATED/'messages.jsonl'
    provenance = COORDINATED/'provenance.jsonl'
    if (digest(path) != manifest['messages_sha256'] or digest(provenance) != manifest['provenance_sha256']
            or digest(DATA/'manifest.json') != manifest['source_manifest_sha256']):
        raise ValueError('Coordinated control or its original family assignment changed')
    reference = json.loads((DATA/'manifest.json').read_bytes())['stages']['exchange']['episodes']
    expected = {case['seed']: case['decisions'] for case in reference}
    rows, source = read(path), read(provenance)
    if len(rows) != len(source) or Counter(r['layout'] for r in source) != expected:
        raise ValueError('Coordinated controls must match exchange exposure on each family')
    cases = manifest['cases']
    if len(cases) != len(expected) or {c['layout']:c['selected'] for c in cases} != expected:
        raise ValueError('Unexpected coordinated review cohort')
    for case in cases:
        family = [r for r in source if r['layout'] == case['layout']]
        starts = [r['tick'] for r in family if r['first_receiver_translation']]
        if (case['review_status'] != 'returned' or starts != [case['first_receiver_motion_tick']]
                or any(r['film_sha256'] != case['film_sha256'] for r in family)):
            raise ValueError('Missing reviewed receiver onset or film identity')
    return path, rows, list(range(len(rows)))


def inputs(stage, ranks, *, historical=False):
    if stage not in STAGES or ranks not in (1,2,4):
        raise ValueError('Use a staged component and one, two or four data-parallel ranks')
    if stage == 'no-exchange' and not historical:
        return coordinated_inputs()
    spec=json.loads((DATA/'manifest.json').read_bytes())['stages'][stage]
    path=DATA/spec['path']
    if digest(path)!=spec['sha256']:
        raise ValueError('Dataset bytes differ from the component manifest')
    rows=read(path)
    if len(rows)!=spec['decisions']:
        raise ValueError('Dataset row count changed')
    indices=list(range(len(rows)))
    if len(rows)%ranks:
        if (stage,ranks,len(rows))!=('shared-pickup',4,254):
            raise ValueError('Undefined exposure schedule')
        # Balance the extra two presentations across instruments and layouts.
        indices.extend([0,sum(e['decisions'] for e in spec['episodes'][:3])])
    return path,rows,indices


def prepare(out, base, stage, ranks):
    path,rows,indices=inputs(stage,ranks)
    prepare_dataset(out,base,stage,ranks,path,rows,indices,stage_manifest(stage))


def prepare_dataset(out, base, stage, ranks, path, rows, indices, manifest):
    identity=checkpoint_identity(base)
    reference=json.loads((HERE.parent/'needle_transfer/cpu-batches.json').read_bytes())['processor_files']
    for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja','processor_config.json'):
        if identity['files'].get(name)!=reference[name]:
            raise ValueError(f'Unexpected checkpoint processor file {name}')
    out=out.resolve()
    with new_plan(out) as dest:
        cfg,_=configs(out,path,out,out)
        cfg.update(model_name_or_path=identity['path'],model_revision=None,max_steps=-1,num_train_epochs=1,
                   save_strategy='epoch',dataloader_drop_last=False)
        write(dest/'sft.yaml',cfg)
        write(dest/'run.json',dict(stage=stage,starting_checkpoint=identity,trainer_ranks=ranks,
                                    unique_decisions=len(rows),presentations=len(indices),optimizer_steps=len(indices)//ranks,
                                    messages_sha256=digest(path),manifest_sha256=digest(manifest),
                                    dataset_manifest=str(manifest.resolve())))


def validated(plan):
    manifest = stage_manifest(plan['stage'])
    historical = plan['stage'] == 'no-exchange' and plan['manifest_sha256'] == digest(DATA/'manifest.json')
    if historical:
        manifest = DATA/'manifest.json'
    path,rows,indices=inputs(plan['stage'],plan['trainer_ranks'],historical=historical)
    if (digest(path)!=plan['messages_sha256'] or digest(manifest)!=plan['manifest_sha256']
            or len(indices)!=plan['presentations'] or len(rows)!=plan['unique_decisions']
            or len(indices)//plan['trainer_ranks']!=plan['optimizer_steps']):
        raise ValueError('Staged data or schedule changed after preparation')
    return path,rows,indices


def text_features(tokenizer,row):
    msgs=row['messages']
    prefix=tokenizer.apply_chat_template(msgs[:-1],enable_thinking=False,add_generation_prompt=True)['input_ids']
    target=tokenizer.encode(msgs[-1]['content'],add_special_tokens=False)+[tokenizer.convert_tokens_to_ids('<turn|>')]
    return dict(input_ids=prefix+target,attention_mask=[1]*(len(prefix)+len(target)),labels=[-100]*len(prefix)+target)


def train(validate_plan=validated, image_stages=('shared-pickup',)):
    from datasets import Dataset
    from competition_prep.training.launch import ActionCollator, check_sdk, update_witness
    from competition_prep.needle_transfer.batches import ActionBatch
    check_sdk()
    from scripts.training import sft as api
    args,cfg,model,dist=api.parse_script_args(api.SFTScriptArguments,api.SFTConfig,api.ModelArguments,api.ParallelismArguments)
    out=Path(cfg.output_dir)
    plan=json.loads((out.parent/'run.json').read_bytes())
    path,rows,indices=validate_plan(plan)
    if (path.resolve()!=Path(args.dataset).resolve() or checkpoint_identity(Path(model.model_name_or_path))!=plan['starting_checkpoint']
            or int(os.environ.get('WORLD_SIZE',1))!=plan['trainer_ranks']):
        raise ValueError('Unexpected data, starting checkpoint or trainer ranks')
    vision=plan['stage'] in image_stages
    ctx=api.init_training_script(args,cfg,model,dist,script_prefix='component',trainer_cls=api.DistributedSFTTrainer)
    policy=api.load_policy_model(ctx,cfg,model,args,vlm_run=vision,attn_default='sdpa')
    if vision:
        api.mark_processor_rendered_rows(policy.tokenizer)
    tokenizer=api.apply_max_length(cfg,args,policy.model,policy.tokenizer)
    processor=api.install_resolved_tokenizer(policy.processing_class,tokenizer)
    if not vision:
        api.apply_text_path_padding_side(tokenizer,False)
    peft=api.configure_adapter_training(args,policy.model,model,'CAUSAL_LM')
    api.apply_vision_options(args,policy.model,model,processor,is_vlm=vision)
    callbacks=api.configure_balancing_and_build_callbacks(args,cfg,policy.model,ctx,multimodal_rows=vision)
    api.disable_trl_dataset_prep(cfg)
    features=rows if vision else [text_features(tokenizer,r) for r in rows]
    collate=ActionBatch(processor) if vision else ActionCollator(tokenizer)
    ds=Dataset.from_dict({'source_index':indices})
    def batch(items):
        keys=[item['source_index'] for item in items]
        return dict(collate([features[i] for i in keys]),source_index=keys)
    counts=Counter()
    tokens=0

    class Measured(api.DistributedSFTTrainer):
        def compute_loss(self,model,inputs,*positional,**kwargs):
            nonlocal tokens
            keys=inputs.pop('source_index')
            if model.training:
                counts.update(map(int,keys))
                tokens+=int((inputs['labels']!=-100).sum().item())
            return super().compute_loss(model,inputs,*positional,**kwargs)

    trainer=Measured(model=policy.model,args=cfg,train_dataset=ds,processing_class=processor,peft_config=peft,
                     data_collator=batch,callbacks=[*callbacks,update_witness()],
                     **api.distributed_trainer_kwargs(args,ctx.parallelism_config,dataset_presharded=False))
    api.run_trainer(trainer,ctx,method_name=f"{plan['stage']} component SFT")
    rank=int(os.environ.get('RANK',0))
    write(out/f'exposure-{rank}.json',dict(rank=rank,counts=counts,loss_tokens=tokens,steps=trainer.state.global_step))
    if trainer.state.global_step!=plan['optimizer_steps']:
        raise ValueError('Actual optimizer step count differs from the component plan')


def coverage(out, validate_plan=validated):
    plan=json.loads((out/'run.json').read_bytes())
    _,_,indices=validate_plan(plan)
    counts=Counter()
    tokens=0
    for rank in range(plan['trainer_ranks']):
        report=json.loads((out/'sft'/f'exposure-{rank}.json').read_bytes())
        if report['rank']!=rank or report['steps']!=plan['optimizer_steps'] or report['loss_tokens']<=0:
            raise ValueError('Incomplete training receipt')
        counts.update(report['counts'])
        tokens+=report['loss_tokens']
    if counts!=Counter(map(str,indices)):
        raise ValueError('Actual decision exposures differ from the plan')
    return dict(stage=plan['stage'],unique=len(counts),presentations=sum(counts.values()),loss_tokens=tokens)


if __name__=='__main__':
    if sys.argv[1:2]==['train']:
        sys.argv.pop(1)
        from halo.entrypoints.script import with_distributed_teardown
        with_distributed_teardown(train)()
    elif sys.argv[1:2]==['coverage']:
        print(json.dumps(coverage(Path(sys.argv[2])),indent=2))
    else:
        cli=argparse.ArgumentParser(description=__doc__)
        cli.add_argument('out',type=Path);cli.add_argument('--base',type=Path,required=True)
        cli.add_argument('--stage',choices=STAGES,required=True);cli.add_argument('--ranks',type=int,required=True)
        a=cli.parse_args();prepare(a.out,a.base,a.stage,a.ranks)
