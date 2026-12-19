import argparse
from pathlib import Path
import pandas as pd
from qpe.evaluate import evaluate


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--metadata',required=True);p.add_argument('--out',required=True)
    p.add_argument('--run',action='append',required=True,help='name=predictions.csv')
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    results=[]
    for value in a.run:
        name,path=value.split('=',1)
        if not name.isidentifier():
            raise ValueError('Use simple identifier names')
        evaluate(a.metadata,path,out/name)
        x=pd.read_csv(out/name/'per_prior_target.csv')
        x['expert']=name
        results.append(x)
    t=pd.concat(results,ignore_index=True)
    t.to_csv(out/'long_comparison.csv',index=False)
    if 'mra' in t:
        keys=['dimension','prior_kind','target_kind']
        t.pivot(index=keys,columns='expert',values='mra').to_csv(out/'mra_comparison.csv')
        # Diagnostic only; choose router on independent development split.
        t.sort_values('mra',ascending=False).drop_duplicates(keys).to_csv(out/'best_expert_diagnostic.csv',index=False)
    t.pivot(index=['dimension','prior_kind','target_kind'],columns='expert',values='coverage').to_csv(out/'coverage_comparison.csv')


if __name__=='__main__':
    main()
