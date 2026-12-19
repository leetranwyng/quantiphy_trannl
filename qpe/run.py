import argparse
import hashlib
import json
import platform
import time
import traceback
import subprocess
from pathlib import Path
import pandas as pd
from qpe.data import normalize,resolve_videos,smoke_sample
from qpe.video import sample
from qpe.prompts import SYSTEM,prompt,number
from qpe.vlm import VLM
from qpe.physics import observation_prompt,json_object,solve

MODELS={'vst-sft':'rayruiyang/VST-7B-SFT','vst-rl':'rayruiyang/VST-7B-RL',
        'vst-3b':'rayruiyang/VST-3B-SFT','qwen25':'Qwen/Qwen2.5-VL-7B-Instruct',
        'metric-base':'Qwen/Qwen3-VL-8B-Instruct'}


def dump(path,data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    temp.replace(path)


def run(a):
    import torch,transformers
    df=normalize(a.metadata)
    if a.limit:
        df=smoke_sample(df,a.limit,a.seed)
    vids=resolve_videos(a.videos)
    missing=set(df.video_id)-set(vids)
    if missing:
        raise ValueError(f'Missing input videos: {sorted(missing)[:10]}')
    model_id=a.model or MODELS.get(a.expert)
    if not model_id:
        raise ValueError('Specify model checkpoint explicitly for metric-checkpoint or iris-transfer')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(a).items() if k not in ['out','retry_errors']}
    cfg['resolved_model']=model_id
    cfg['data_sha256']=hashlib.sha256(Path(a.metadata).read_bytes()).hexdigest()
    cfg['selected_ids']=df.id.tolist()
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text(encoding='utf-8'))!=cfg:
            raise ValueError('Existing run has different configuration. Use a new out directory.')
    else:
        dump(out/'config.json',cfg)
    vlm=VLM(model_id,a.revision,a.adapter,a.int4,a.max_tokens)
    env={'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,
         'model_revision':vlm.revision,'gpu':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    env['device_map']=getattr(vlm.model,'hf_device_map',{})
    env['device_map']={k:str(v) for k,v in env['device_map'].items()}
    if a.expert=='iris-latent-transfer':
        if not a.iris_repo:
            raise ValueError('Pass --iris-repo for the native latent adaptation')
        env['iris_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.iris_repo,text=True).strip()
    if (out/'environment.json').exists():
        previous=json.loads((out/'environment.json').read_text(encoding='utf-8'))
        if previous['model_revision']!=vlm.revision or previous.get('iris_commit')!=env.get('iris_commit'):
            raise ValueError('Checkpoint revision changed; use a new run directory')
    dump(out/'environment.json',env)
    records=[]
    for row in df.itertuples(index=False):
        key=hashlib.sha256(row.id.encode()).hexdigest()[:16]
        trace=out/'traces'/key;trace.mkdir(parents=True,exist_ok=True)
        result_path=trace/'prediction.json'
        if result_path.exists():
            result=json.loads(result_path.read_text(encoding='utf-8'))
            if not (a.retry_errors and result.get('status')=='error'):
                records.append(result);continue
        rec={'id':row.id,'video_id':row.video_id,'question':row.question,'prior':row.prior,
             'video_type':row.video_type,'inference_type':row.inference_type,'parsed_value':None,'status':'error'}
        start=time.perf_counter()
        try:
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            frames,times,info=sample(vids[row.video_id],a.frames,a.max_side)
            dump(trace/'input.json',{'question':row.question,'prior':row.prior,'times':times,**info})
            for i,img in enumerate(frames):
                img.save(trace/f'frame_{i:02}.jpg',quality=92)
            # Never pass category, answer, depth_info, or other labelled metadata to the model.
            if a.expert in ('iris-transfer','iris-latent-transfer'):
                obs_prompt=observation_prompt(row.question,row.prior,frames,times)
                (trace/'observation_prompt.txt').write_text(obs_prompt,encoding='utf-8')
                raw=vlm.generate(frames,times,obs_prompt,'Return measurements as JSON from the supplied frames. Do not guess invisible points.')
                (trace/'observations_raw.txt').write_text(raw,encoding='utf-8')
                try:
                    obj=json_object(raw);dump(trace/'observations.json',obj)
                    w,h=frames[0].size
                    for k in (1,5):
                        try:
                            if a.expert=='iris-latent-transfer':
                                from qpe.iris_latent import solve_latent
                                value,details=solve_latent(obj,row.prior,times,frames,a.iris_repo,a.iris_epochs,k)
                            else:
                                value,details=solve(obj,row.prior,times,w,h,k)
                            rec[f'k{k}_value']=value
                            dump(trace/f'fit_k{k}.json',details)
                        except (ValueError,KeyError,TypeError,IndexError,RuntimeError) as exc:
                            rec[f'k{k}_value']=None
                            rec[f'k{k}_error']=str(exc)
                except ValueError as exc:
                    rec['observation_error']=str(exc)
                rec['parsed_value']=rec.get(f'k{a.horizon}_value')
                rec['solver_value']=rec['parsed_value']
                rec['source']='iris-latent-aligned' if a.expert=='iris-latent-transfer' else 'iris-inspired-observation-fit'
            if a.expert not in ('iris-transfer','iris-latent-transfer') or (a.fallback and rec['parsed_value'] is None):
                p=prompt(row.question,row.prior,times)
                if a.expert.startswith('metric-'):
                    p += '\nIdentify the anchor and target, estimate perspective and depth differences, determine the relative physical measurement, check consistency with the prior, and convert the result to the requested unit.'
                (trace/'prompt.txt').write_text(SYSTEM+'\n\n'+p,encoding='utf-8')
                raw=vlm.generate(frames,times,p,SYSTEM)
                (trace/'raw_output.txt').write_text(raw,encoding='utf-8')
                rec['parsed_value']=number(raw)
                rec['source']='vlm-fallback' if a.expert in ('iris-transfer','iris-latent-transfer') else a.expert
            rec['status']='ok' if rec['parsed_value'] is not None else 'abstain'
        except Exception as exc:
            rec['error']=str(exc)
            (trace/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rec['elapsed_seconds']=time.perf_counter()-start
        rec['peak_vram_gib']=[round(torch.cuda.max_memory_allocated(i)/2**30,3) for i in range(torch.cuda.device_count())]
        dump(result_path,rec)
        records.append(rec)
        dfout=pd.DataFrame(records)
        tmp=out/'predictions.tmp.csv'
        dfout.to_csv(tmp,index=False);tmp.replace(out/'predictions.csv')
        print(f'{len(records)}/{len(df)} {row.id} {rec["status"]} {rec["parsed_value"]}',flush=True)
    pd.DataFrame(records).to_csv(out/'predictions.csv',index=False)
    if a.expert in ('iris-transfer','iris-latent-transfer'):
        for k in (1,5):
            p=pd.DataFrame(records)
            p['parsed_value']=p.get(f'k{k}_value',pd.Series([None]*len(p)))
            p.to_csv(out/f'solver_k{k}.csv',index=False)
    if not any(r['status']=='ok' for r in records):
        raise RuntimeError('No valid predictions. Inspect traces and model configuration.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['metadata','videos','out']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--expert',choices=[*MODELS,'metric-checkpoint','iris-transfer','iris-latent-transfer'],required=True)
    p.add_argument('--model');p.add_argument('--revision',default='main');p.add_argument('--adapter')
    p.add_argument('--frames',type=int,default=8);p.add_argument('--max-side',type=int,default=640)
    p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-tokens',type=int,default=768)
    p.add_argument('--horizon',type=int,choices=[1,5],default=5)
    p.add_argument('--iris-repo');p.add_argument('--iris-epochs',type=int,default=2)
    p.add_argument('--fallback',action='store_true');p.add_argument('--int4',action='store_true')
    p.add_argument('--retry-errors',action='store_true')
    run(p.parse_args())
