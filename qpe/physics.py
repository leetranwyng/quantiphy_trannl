"""Observation-space adaptation of the IRIS one/multi-step objective.

This is a training-free geometric solver, separate from the upstream latent model.
"""
import json
import re
import numpy as np

UNITS = {'m':1.,'cm':.01,'mm':.001,'km':1000.,'m/s':1.,'cm/s':.01,'mm/s':.001,
         'km/h':1000/3600,'m/s^2':1.,'cm/s^2':.01,'mm/s^2':.001}
KINDS = {'size': {'m','cm','mm','km'},
         'velocity':{'m/s','cm/s','mm/s','km/h'},
         'acceleration':{'m/s^2','cm/s^2','mm/s^2'}}


def json_object(raw):
    decoder = json.JSONDecoder()
    for m in re.finditer(r'\{',raw):
        try:
            obj, _ = decoder.raw_decode(raw[m.start():])
            if isinstance(obj,dict) and 'prior' in obj and 'target' in obj:
                return obj
        except ValueError:
            pass
    raise ValueError('No observation JSON')


def observation_prompt(question, prior, frames, times):
    w,h = frames[0].size
    return f"""Prior: {prior}
Question: {question}
There are {len(times)} frames, indexed 0 through {len(times)-1}, of {w}x{h} pixels.
Return ONLY JSON containing the visual measurements and the metadata below. Do not answer the question directly.
If camera movement, perspective, foreshortening, or depth variation makes a shared pixel-to-world scale unreliable, set planar_fixed_camera to false.
Identify the actual reference quantity described by the prior and the requested target.
Objects can differ. For size, measure the two endpoints of the specific length in each visible frame, including ruler tick spacing when that is the prior. For motion, track one consistent physical point (e.g. the same tip), in original pixel coordinates from top left. Use null points when invisible.
For motion, choose average_speed, average_velocity, instantaneous, or magnitude (acceleration). If interval/event ambiguity cannot be resolved, set planar_fixed_camera false.
Use the requested answer unit. Only unit symbols m, cm, mm, km, m/s, cm/s, mm/s, km/h, m/s^2, cm/s^2, mm/s^2.
JSON schema example (replace values and arrays based on the evidence):
{{"planar_fixed_camera":true,"prior":{{"kind":"size","value":1.0,"unit":"cm","mode":"length","points":[{{"i":0,"p":[10,20],"q":[40,20]}}]}},"target":{{"kind":"velocity","unit":"cm/s","mode":"average_speed","points":[{{"i":0,"p":[10,20]}},{{"i":1,"p":[20,20]}},{{"i":2,"p":[30,20]}}]}}}}
For instantaneous velocity/acceleration include "time":seconds. Use only visible frame indices for each quantity; no estimated world coordinates."""


def observations(item,times,w,h):
    result=[]
    for row in item['points']:
        i = int(row['i'])
        if i<0 or i>=len(times):
            raise ValueError('frame index out of range')
        if row.get('p') is None or (item['kind']=='size' and row.get('q') is None):
            continue
        p=np.asarray(row['p'],dtype=float)
        if p.shape!=(2,) or not np.isfinite(p).all() or not (0<=p[0]<=w and 0<=p[1]<=h):
            raise ValueError('Invalid pixel point')
        q=None
        if item['kind']=='size':
            q=np.asarray(row['q'],dtype=float)
            if q.shape!=(2,) or not np.isfinite(q).all() or not (0<=q[0]<=w and 0<=q[1]<=h):
                raise ValueError('Invalid endpoint')
        result.append((times[i],p,q))
    result.sort(key=lambda r:r[0])
    if len({r[0] for r in result})!=len(result):
        raise ValueError('Duplicate observation time')
    return result


def fit_motion(t,p,horizon):
    """Fit constant-acceleration displacement using pairwise rollout constraints.
    K=1 uses neighboring observations; K=5 adds longer horizons.
    Actual frame intervals are used for each pair.
    """
    t=np.asarray(t,dtype=float)
    p=np.asarray(p,dtype=float)
    t=t-t[0]
    if len(t)<3 or np.any(np.diff(t)<=0):
        raise ValueError('Need at least three ordered observations')
    weights=[1.,1.,.5,.5,.25]
    A=[]; B=[]
    for k in range(1,min(horizon,len(t)-1)+1):
        for i in range(len(t)-k):
            j=i+k
            weight=np.sqrt(weights[k-1])
            A.append(weight*np.array([t[j]-t[i],.5*(t[j]**2-t[i]**2)]))
            B.append(weight*(p[j]-p[i]))
    A,B=np.asarray(A),np.asarray(B)
    coef,_,rank,_=np.linalg.lstsq(A,B,rcond=None)
    if rank<2:
        raise ValueError('Ill-conditioned time samples')
    v,a=coef
    trajectory=t[:,None]*v+.5*t[:,None]**2*a
    intercept=np.mean(p-trajectory,axis=0)
    error=float(np.sqrt(np.mean(np.sum((p-trajectory-intercept)**2,axis=1))))
    return v,a,error


def quantity(item,times,w,h,horizon):
    kind=item['kind']
    if item['unit'] not in KINDS.get(kind,set()):
        raise ValueError('Invalid kind/unit pair')
    rows=observations(item,times,w,h)
    if kind=='size':
        if not rows:
            raise ValueError('No valid length')
        lengths=np.array([np.linalg.norm(r[1]-r[2]) for r in rows])
        return float(np.median(lengths)),{'lengths_px':lengths.tolist()}
    t=np.array([r[0] for r in rows])
    p=np.array([r[1] for r in rows])
    v,a,res=fit_motion(t,p,horizon)
    span=t[-1]-t[0]
    extent=max(1.,float(np.max(np.linalg.norm(p-p[0],axis=1))))
    if res/extent>.20:
        raise ValueError('Constant-acceleration fit residual too high')
    mode=item['mode']
    if kind=='acceleration' and mode in ('magnitude','instantaneous'):
        value=np.linalg.norm(a)
    elif kind=='velocity' and mode=='average_velocity':
        value=np.linalg.norm(v+.5*span*a)
    elif kind=='velocity' and mode=='average_speed':
        u=np.linspace(0,span,101)
        value=np.mean(np.linalg.norm(v+u[:,None]*a,axis=1))
    elif kind=='velocity' and mode=='instantaneous':
        q=float(item['time'])-t[0]
        if not 0<=q<=span:
            raise ValueError('Instant outside observed range')
        value=np.linalg.norm(v+q*a)
    else:
        raise ValueError('Unsupported physical mode')
    return float(value),{'v0_px_s':v.tolist(),'a_px_s2':a.tolist(),'fit_error_px':res,'times':t.tolist(),'points':p.tolist()}


def solve(obj,prior_text,times,w,h,horizon):
    if obj.get('planar_fixed_camera') is not True:
        raise ValueError('Shared planar scale unsupported')
    ref,target=obj['prior'],obj['target']
    physical=float(ref['value'])
    # Refuse hallucinated numerical priors. The VLM must transcribe a literal.
    literals=[float(x) for x in re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?',prior_text)]
    if not any(np.isclose(physical,x) for x in literals):
        raise ValueError('Prior value absent from supplied text')
    r,rd=quantity(ref,times,w,h,horizon)
    y,yd=quantity(target,times,w,h,horizon)
    if not np.isfinite(r) or r<=1e-6 or physical<=0:
        raise ValueError('Degenerate calibration')
    scale=physical*UNITS[ref['unit']]/r
    prediction=scale*y/UNITS[target['unit']]
    if not np.isfinite(prediction):
        raise ValueError('Invalid prediction')
    return prediction,{'horizon':horizon,'scale_m_px':scale,'reference':rd,'target':yd,'r_px':r,'y_px':y}
