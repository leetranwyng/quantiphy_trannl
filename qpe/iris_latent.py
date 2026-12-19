"""Experimental transfer of upstream latent dynamics to QuantiPhy.

Fit the actual IRIS unified model on an image crop, then estimate an affine
latent-to-pixel map using VLM-grounded points. This is a new adaptation, not an
official IRIS benchmark protocol. The fit is from scratch, per clip.
"""
import copy
import sys
from pathlib import Path
import numpy as np
from qpe.physics import observations,solve


def align_quantity(item,frames,times,repo,epochs,horizon):
    if item['kind']=='size':
        return item,{'mode':'direct_visual_endpoints'}
    import torch
    import yaml
    import cv2
    sys.path.insert(0,str(Path(repo).resolve()))
    from scripts.run_unified_delfys75 import train_one_video
    w,h=frames[0].size
    rows=observations(item,times,w,h)
    if len(rows)<6:
        raise ValueError('Latent rollout requires at least six visible observations')
    t=np.array([r[0] for r in rows])
    points=np.array([r[1] for r in rows])
    delta=np.diff(t)
    dt=float(np.mean(delta))
    if dt<=0 or np.max(np.abs(delta-dt))/dt>.15:
        raise ValueError('IRIS requires approximately uniform sampling')
    idx=[times.index(float(r[0])) for r in rows]
    lo=np.floor(points.min(axis=0)-np.array([w,h])*.12).astype(int).clip(0,[w-1,h-1])
    hi=np.ceil(points.max(axis=0)+np.array([w,h])*.12).astype(int).clip(lo+1,[w,h])
    seq=[]
    for i in idx:
        crop=np.asarray(frames[i])[lo[1]:hi[1],lo[0]:hi[0]]
        seq.append(cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(100,56))/255.)
    video=torch.from_numpy(np.asarray(seq,dtype=np.float32)[None,:,None,:,:]).cuda()
    config=yaml.safe_load((Path(repo)/'config_unified.yaml').read_text())
    config.update(dt=dt,epochs=epochs,num_objects=1,use_multistep_loss=horizon>1,
        multistep_num_steps=5,multistep_step_weights=[1.,1.,.5,.5,.25])
    torch.manual_seed(42);np.random.seed(42)
    model,stats=train_one_video(config,video,torch.device('cuda'),epochs,0)
    with torch.no_grad():
        z=model.encode_sequence(video)[0,:,0,0].detach().cpu().numpy()
    del model,video
    if not np.isfinite(z).all() or np.std(z)<1e-7:
        raise ValueError('Collapsed IRIS latent trajectory')
    A=np.column_stack([np.ones(len(z)),z])
    mapping=np.linalg.lstsq(A,points,rcond=None)[0]
    aligned=A@mapping
    extent=max(1.,np.max(np.linalg.norm(points-points[0],axis=1)))
    residual=float(np.sqrt(np.mean(np.sum((aligned-points)**2,axis=1))))
    if residual/extent>.20:
        raise ValueError('Latent-to-pixel alignment failed')
    modified=copy.deepcopy(item)
    modified['points']=[{'i':i,'p':pt.clip([0,0],[w,h]).tolist()} for i,pt in zip(idx,aligned)]
    return modified,{'dt':dt,'crop':[lo.tolist(),hi.tolist()],'latent':z.tolist(),
        'latent_params':stats,'pixel_alignment':mapping.tolist(),'alignment_rmse_px':residual,
        'observed_points':points.tolist(),'aligned_points':aligned.tolist()}


def solve_latent(obj,prior,times,frames,repo,epochs,horizon):
    if obj.get('planar_fixed_camera') is not True:
        raise ValueError('Shared planar scale unsupported')
    if obj['target']['kind']==obj['prior']['kind']=='size':
        raise ValueError('No dynamics to fit in static-static question')
    aligned=copy.deepcopy(obj)
    details={}
    for role in ('prior','target'):
        aligned[role],details[role]=align_quantity(obj[role],frames,times,repo,epochs,horizon)
    value,calibration=solve(aligned,prior,times,*frames[0].size,horizon)
    return value,{'alignment':details,'calibration':calibration,'epochs':epochs}
