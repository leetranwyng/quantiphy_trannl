import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from qpe.data import normalize

THRESHOLDS=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,.95])


def evaluate(metadata,predictions,out):
    d=normalize(metadata)
    p=pd.read_csv(predictions,dtype={'id':str})
    if p.id.duplicated().any() or not set(p.id)<=set(d.id):
        raise ValueError('Duplicate or unknown prediction IDs')
    # Keep missing rows in the denominator. Do not score unknown targets.
    d=d.merge(p[['id','parsed_value']],on='id',how='left',validate='one_to_one')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d['parsed_value']=pd.to_numeric(d.parsed_value,errors='coerce')
    d['valid']=np.isfinite(d.parsed_value)
    if 'answer' in d:
        gt=pd.to_numeric(d.answer,errors='coerce')
        eligible=np.isfinite(gt)&(gt!=0)
        e=(d.parsed_value.abs()-gt).abs()/gt
        d['mra']=np.where(eligible,((e.to_numpy()[:,None] < (1-THRESHOLDS)).mean(axis=1)),np.nan)
        d['acc10']=np.where(eligible,e<=.1,np.nan)
    d.to_csv(out/'per_question.csv',index=False)
    keys=['category','inference_type']
    stats={'n':('id','size'),'coverage':('valid','mean')}
    if 'mra' in d:
        stats.update(mra=('mra','mean'),acc10=('acc10','mean'),scorable=('mra','count'))
    groups=d.groupby(keys,dropna=False).agg(**stats).reset_index()
    groups.to_csv(out/'per_subtask.csv',index=False)
    categories=d.groupby('category',dropna=False).agg(**stats).reset_index()
    categories.to_csv(out/'per_category.csv',index=False)
    fine=d.groupby(['dimension','prior_kind','target_kind'],dropna=False).agg(**stats).reset_index()
    fine.to_csv(out/'per_prior_target.csv',index=False)
    if 'mra' in categories:
        print('Official-style macro MRA (S2,D2,S3,D3):',categories.mra.mean() if set(categories.category)=={'S2','D2','S3','D3'} else 'incomplete categories')
    print(groups.to_string(index=False))
    return groups


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--metadata',required=True);ap.add_argument('--predictions',required=True);ap.add_argument('--out',required=True)
    a=ap.parse_args();evaluate(a.metadata,a.predictions,a.out)
