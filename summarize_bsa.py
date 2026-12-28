"""Recover all test metrics from per-user ranks and compare paired runs."""
import json, argparse
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = [f'{m}@{k}' for k in (5,10,20) for m in ('HR','NDCG')]


def detail(file):
    d = pd.read_csv(file).set_index('uid').sort_index()
    assert d.index.is_unique and d['rank'].min()>=1
    for k in (5,10,20):
        d[f'HR@{k}'] = (d['rank']<=k).astype(float)
        d[f'NDCG@{k}'] = d[f'HR@{k}']/np.log2(1+d['rank'])
    return d


def summarize(path):
    runs, pairs, groups, gates = [], [], [], []
    for f in sorted(path.glob('*/*/*.json')):
        if f.stem=='config':
            continue
        r = json.loads(f.read_text())
        d = detail(f.with_name(f.stem+'_test.csv'))
        np.testing.assert_allclose(d[METRICS].mean(),[r[k] for k in METRICS])
        assert len(d)==r['users']
        runs.append(r)
        if f.stem=='Adaptive':
            for col in d.filter(regex='^alpha').columns:
                gates.append(dict(dataset=r['dataset'],seed=r['seed'],layer=col,
                                  mean=d[col].mean(),sd=d[col].std(),p05=d[col].quantile(.05),p95=d[col].quantile(.95)))
        for group,df in d.groupby(pd.qcut(d.history,[0,.333,.667,1],duplicates='drop'),observed=True):
            groups.append(dict(dataset=r['dataset'],seed=r['seed'],model=f.stem,
                               history_range=str(group),users=len(df),**df[METRICS].mean().to_dict()))
    t = pd.DataFrame(runs)
    t.to_csv(path/'runs.csv',index=False)
    pd.DataFrame(groups).to_csv(path/'history_groups.csv',index=False)
    pd.DataFrame(gates).to_csv(path/'gates.csv',index=False)
    summary = t.groupby(['dataset','model'])[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary['seeds'] = t.groupby(['dataset','model']).size()
    summary.to_csv(path/'summary.csv')
    print(summary[['HR@10_mean','NDCG@10_mean','HR@20_mean','NDCG@20_mean','seeds']].to_string())
    for ds,rows in t.groupby('dataset'):
        for ref in ['BSARec','Global','SASRec']:
            deltas = []
            for seed,part in rows.groupby('seed'):
                if not {'Adaptive',ref}<=set(part.model):
                    continue
                folder=path/ds.removeprefix('BSA_')/str(seed)
                x,y=[detail(folder/(m+'_test.csv')) for m in ('Adaptive',ref)]
                assert x.history.equals(y.history)
                deltas.append((x['NDCG@20']-y['NDCG@20']).to_numpy())
            if not deltas:
                continue
            # Resample users after averaging paired differences over seeds.
            delta=np.mean(deltas,axis=0)
            rng=np.random.default_rng(2026)
            boot=np.concatenate([rng.choice(delta,(100,len(delta))).mean(axis=1) for _ in range(20)])
            low,high=np.quantile(boot,[.025,.975])
            pairs.append(dict(dataset=ds,comparison='Adaptive - '+ref,seeds=len(deltas),
                              users=len(delta),ndcg20_delta=delta.mean(),lower=low,upper=high,
                              wins=sum(d.mean()>0 for d in deltas)))
    print(pd.DataFrame(pairs).to_string(index=False))
    pd.DataFrame(pairs).to_csv(path/'paired.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path,nargs='?',default=Path('results/pilot'))
    summarize(p.parse_args().path)

