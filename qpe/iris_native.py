"""Run original IRIS unified one/multi-step per-video fitting on IRIS itself.

The original model is initialized from scratch on each clip. This is not VLM
fine-tuning. Use explicit --train-from-scratch to enable the original optimization.
"""
import argparse
import os
import sys
import subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--limit',type=int,default=2);p.add_argument('--train-from-scratch',action='store_true')
    a=p.parse_args()
    if not a.train_from_scratch:
        raise SystemExit('Enable original per-clip fitting explicitly. No pretrained unified checkpoint is required by upstream.')
    repo=Path(a.repo).resolve();dataset=Path(a.dataset).resolve();out=Path(a.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(repo))
    os.chdir(repo)
    import numpy as np
    import torch
    import yaml
    from src.utils.video2npy import process_video
    from scripts.run_unified_delfys75 import get_dynamics_from_path,config_for_dynamics,train_one_video
    import csv
    config=yaml.safe_load((repo/'config_unified.yaml').read_text())
    candidates=[f for f in sorted(dataset.rglob('*')) if f.suffix.lower()=='.mp4' and 'mask' not in f.name.lower() and get_dynamics_from_path(str(f.relative_to(dataset)))]
    if not candidates:
        raise RuntimeError('No IRIS video in original phenomenon folders. Check dataset layout.')
    rows=[]
    for file in candidates[:a.limit or None]:
        dynamics=get_dynamics_from_path(str(file.relative_to(dataset)))
        data=process_video(str(file),100,56)
        if data is None or len(data)==0:
            print('Skipping too-short clip',file);continue
        seq=torch.from_numpy(np.asarray(data)[0:1].astype(np.float32)).cuda()
        for k in (1,5):
            torch.manual_seed(42);np.random.seed(42)
            cfg=config_for_dynamics(dict(config,dt=.05,epochs=a.epochs,
                use_multistep_loss=k>1,multistep_num_steps=5,
                multistep_step_weights=[1.,1.,.5,.5,.25]),dynamics)
            model,params=train_one_video(cfg,seq,torch.device('cuda'),a.epochs,1 if a.epochs<10 else 50)
            rows.append([str(file.relative_to(dataset)),dynamics,k,a.epochs,*params])
            print(rows[-1],flush=True)
            with (out/'iris_latent_parameters.csv').open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['video','dynamics','K','epochs','alpha','beta','max_z','min_z','z0','z1']);writer.writerows(rows)
            del model
            torch.cuda.empty_cache()
    (out/'upstream_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],text=True))
    if not rows:
        raise RuntimeError('No usable IRIS video.')


if __name__=='__main__':
    main()
