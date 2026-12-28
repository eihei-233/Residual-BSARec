"""Build reproducible paired estimates from all single-target full-catalog ranks."""
from pathlib import Path
import json,argparse
import pandas as pd
import numpy as np
from summarize_bsa import detail,METRICS

ROOT=Path(__file__).resolve().parent


def ndcg(rank):
    return (rank<=20)/np.log2(1+rank)


def audit(file):
    row=json.loads(file.read_text())
    directory=file.parent
    c=json.loads((directory/'config.json').read_text())
    assert c['device']=='cuda' and c['history_max']==50 and c['include_empty']
    assert c['batch']==256 and c['dropout']==.5 and c['emb_size']==64 and c['num_layers']==2
    assert c['seed']==row['seed'] and c['dataset']==row['dataset']
    assert file.with_suffix('.pt').is_file()
    progress=pd.read_csv(directory/(file.stem+'_dev.csv'))
    assert len(progress)==row['epochs_run'] and np.isfinite(progress.to_numpy()).all()
    assert row['best_epoch']==1+progress['NDCG@20'].argmax()
    assert np.isclose(row['dev_ndcg20'],progress['NDCG@20'].max())
    since_best=progress.epoch-progress.best_epoch
    assert (since_best.iloc[:-1]<c['patience']).all()
    assert (row['stop']=='patience' and since_best.iloc[-1]==c['patience']) or (
        row['stop']=='limit' and len(progress)==c['epochs'])
    frame=detail(directory/(file.stem+'_test.csv'))
    assert row['users']==len(frame)
    np.testing.assert_allclose(frame[METRICS].mean(),[row[k] for k in METRICS],atol=1e-10)
    row['dataset']=row['dataset'].removeprefix('BSA_')
    return row,frame


def paired(ranks,ref):
    # Pair identical users and seeds. Resample users as clusters, keeping seed tuples together.
    dif=ndcg(ranks['Residual'])-ndcg(ranks[ref])
    x=dif.mean(axis=0)
    rng=np.random.default_rng(2026)
    boot=np.concatenate([rng.choice(x,(100,len(x))).mean(axis=1) for _ in range(50)])
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(reference=ref,delta=x.mean(),relative_pct=x.mean()/ndcg(ranks[ref]).mean()*100,
                seed_sd=dif.mean(axis=1).std(ddof=1),wins=int((dif.mean(axis=1)>0).sum()),
                low=lo,high=hi,users=len(x),**{f'delta_{s}':d for s,d in zip([42,43,44],dif.mean(axis=1))})


def aggregate(root):
    results=[]
    comparisons=[]
    strata=[]
    history_pairs=[]
    for dataset in ['Grocery','ML1M']:
        ranks={}
        reference=None
        for file in sorted((root/dataset).glob('*/*.json')):
            if file.stem=='config':
                continue
            row,frame=audit(file)
            results.append(row)
            if reference is None:
                reference=frame.history
            assert reference.equals(frame.history)
            ranks.setdefault(file.stem,{})[row['seed']]=frame['rank'].values
        if not ranks:
            continue
        full={key:np.stack([val[s] for s in [42,43,44]]) for key,val in ranks.items() if set(val)=={42,43,44}}
        if 'Residual' not in full:
            continue
        for ref in full:
            if ref!='Residual':
                comparisons.append(dict(dataset=dataset,**paired(full,ref)))
        bins=pd.qcut(reference,q=[0,1/3,2/3,1],duplicates='drop')
        for interval,group in reference.groupby(bins,observed=True):
            mask=(bins==interval).values
            if 'BSARec' in full:
                comp=paired({name:full[name][:,mask] for name in ['BSARec','Residual']},'BSARec')
                history_pairs.append(dict(dataset=dataset,min_history=group.min(),max_history=group.max(),
                    weighted_delta=comp['delta']*mask.mean(),**comp))
            for name,v in full.items():
                score=ndcg(v[:,mask]).mean(axis=1)
                strata.append(dict(dataset=dataset,min_history=group.min(),max_history=group.max(),
                    users=len(group),model=name,ndcg20=score.mean(),sd=score.std(ddof=1),
                    hr20=(v[:,mask]<=20).mean()))
    t=pd.DataFrame(results)
    t.to_csv(root/'runs.csv',index=False)
    summary=t.groupby(['dataset','model'])[METRICS+['best_epoch','epochs_run']].agg(['mean','std'])
    summary.columns=['_'.join(col) for col in summary.columns]
    summary['seeds']=t.groupby(['dataset','model']).size()
    summary.to_csv(root/'summary.csv')
    pd.DataFrame(comparisons).to_csv(root/'paired.csv',index=False)
    pd.DataFrame(strata).to_csv(root/'history_groups.csv',index=False)
    pd.DataFrame(history_pairs).to_csv(root/'history_paired.csv',index=False)
    print(summary[['HR@10_mean','NDCG@10_mean','HR@20_mean','NDCG@20_mean','NDCG@20_std','best_epoch_mean','seeds']])
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(t.groupby('stop').size().to_dict(),'training hours',t.seconds.sum()/3600)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/converged')
    aggregate(ROOT/p.parse_args().out)

