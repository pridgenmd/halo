"""Recover Stage 3c-55 from the two saved adapters with the official Halo merger.

Run inside the pinned Halo environment with the original Gemma snapshot
cached in HF_HOME. All outputs must be fresh, outside the source tree.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

def digest(file):
    with file.open('rb') as f:
        return __import__('hashlib').file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser()
    for opt in ('halo','kit','sft','preference','out'):
        parser.add_argument('--'+opt,required=True,type=Path)
    args=parser.parse_args()
    for var in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HUGGINGFACE_HUB_TOKEN'):
        os.environ.pop(var,None)
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1')
    from huggingface_hub import snapshot_download
    kit=args.kit.resolve(strict=True)
    halo=args.halo.resolve(strict=True)
    out=args.out.resolve()
    if out.exists() or out.is_relative_to(halo) or out.is_relative_to(kit):
        raise ValueError('A fresh external output directory is required')
    sys.path.insert(0,str(kit))
    import results
    from competition_prep.training.study import checkpoint_identity
    frozen=results.read(kit/'freeze.json')
    results.check_freeze(frozen)
    assert frozen['candidate']==['v12_1_stage1_sft_1292','v12_3_stage3c_smpo_55']
    pin=results.read(kit/'base-weights.json')
    base=Path(snapshot_download(pin['repository'],revision=pin['revision'],local_files_only=True,
              allow_patterns=['*.safetensors','*.json','*.jinja']))
    assert checkpoint_identity(base)['files']==frozen['base']
    out.mkdir(parents=True,exist_ok=False)
    merge=halo/'scripts/after_training/merge_peft_adapters.py'
    parent=base
    for i,(adapter,stage) in enumerate(zip([args.sft,args.preference],frozen['stages'],strict=True)):
        adapter=adapter.resolve(strict=True)
        for name,key in [('adapter_config.json','config_sha256'),('adapter_model.safetensors','adapter_sha256')]:
            if digest(adapter/name)!=stage[key]:
                raise ValueError('Adapter identity mismatch '+str(adapter/name))
        selected=adapter
        if i:
            # Relocate only the base pointer in a scratch copy. Original files stay unchanged.
            selected=out/'relocated_adapter'
            selected.mkdir()
            config=json.loads((adapter/'adapter_config.json').read_text())
            assert config['base_model_name_or_path']==stage['base']
            config['base_model_name_or_path']=str(parent)
            (selected/'adapter_config.json').write_text(json.dumps(config,indent=2)+'\n')
            shutil.copyfile(adapter/'adapter_model.safetensors',selected/'adapter_model.safetensors')
        target=out/('candidate' if i else 'stage1')
        cmd=[sys.executable,str(merge),'--adapter_dir',str(selected),'--output_dir',str(target),'--streaming']
        if not i: cmd.extend(['--base_revision',pin['revision']])
        subprocess.run(cmd,cwd=halo,check=True)
        for name in ('chat_template.jinja','processor_config.json','tokenizer_config.json','tokenizer.json'):
            shutil.copyfile(parent/name,target/name)
        parent=target
    actual=checkpoint_identity(parent)['files']
    if actual!=frozen['trained']:
        raise ValueError('Rebuilt file identity mismatch '+str([k for k in set(actual)|set(frozen['trained']) if actual.get(k)!=frozen['trained'].get(k)]))
    print('All original and merged files match the selected freeze',digest(kit/'freeze.json'),flush=True)

if __name__=='__main__':main()
