"""Audit best checkpoints and perform layer interventions without retraining or tuning."""
import argparse,json,math
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from run_bsa import ROOT,build,SeqReader,CatalogRunner,samples,metrics


def measure_gate(gate,base,limit):
    lo,hi=torch.sigmoid(torch.tensor([base-limit,base+limit],dtype=torch.float64)).numpy()
    assert gate.min()>=lo-1e-6 and gate.max()<=hi+1e-6
    return dict(mean=gate.mean(),sd=gate.std(),q05=gate.quantile(.05),q95=gate.quantile(.95),
                low_bound=lo,high_bound=hi,near_boundary=np.mean((gate-lo<.005)|(hi-gate<.005)))


@torch.no_grad()
def probe(checkpoint,runner,reader,c):
    net=build('Residual',reader,c)
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=c.device))
    net.eval()
    best,dev=runner.rank(net,1)
    raw,orig=runner.rank(net,2)
    Saved=pd.read_csv(checkpoint.with_name('Residual_test.csv'))
    np.testing.assert_array_equal(orig.uid,Saved.uid)
    np.testing.assert_array_equal(orig['rank'],Saved['rank'])
    expected=json.loads(checkpoint.with_suffix('.json').read_text())
    np.testing.assert_allclose(best['NDCG@20'],expected['dev_ndcg20'],atol=1e-7)
    base=math.log(c.alpha/(1-c.alpha))
    layers=[]
    for i,block in enumerate(net.blocks):
        key='alpha'+str(i+1)
        layers.append(dict(layer=i+1,validation_mean=dev[key].mean(),**measure_gate(orig[key],base,c.gate_lambda)))
    probes=[]
    ranks=orig[['uid','rank']].copy()
    for condition in ['fixed_prior','validation_mean','freeze_first','freeze_second','half_amplitude']:
        handles=[]
        for i,block in enumerate(net.blocks):
            if (condition=='freeze_first' and i==1) or (condition=='freeze_second' and i==0):
                continue
            alpha=c.alpha if condition=='fixed_prior' else layers[i]['validation_mean']
            const=math.log(alpha/(1-alpha))
            if condition=='half_amplitude':
                hook=lambda module,args,out: base+.5*(out-base)
            else:
                hook=lambda module,args,out,v=const: torch.full_like(out,v)
            handles.append(block.gate.register_forward_hook(hook))
        altered,detail=runner.rank(net,2)
        np.testing.assert_array_equal(orig.uid,detail.uid)
        ranks[condition]=detail['rank']
        for h in handles:
            h.remove()
        probes.append(dict(condition=condition,original=raw['NDCG@20'],altered=altered['NDCG@20'],
            original_minus_altered=raw['NDCG@20']-altered['NDCG@20'],
            rank_changed=np.mean(orig['rank']!=detail['rank']),**altered))
    ranks.to_csv(checkpoint.with_name('Residual_intervention_ranks.csv'),index=False)
    return layers,probes


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results/converged')
    a=parser.parse_args()
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    root=ROOT/a.out
    gates,probes=[],[]
    for ds in ('Grocery','ML1M'):
        reader=None
        for f in sorted((root/ds).glob('*/Residual.json')):
            c=SimpleNamespace(**json.loads((f.parent/'config.json').read_text()))
            c.path=str(ROOT/'data')
            if reader is None:
                reader=SeqReader(c)
                data=samples(reader,50,c.device,1,c.seed,True)
            layers,tests=probe(f.with_suffix('.pt'),CatalogRunner(c,data),reader,c)
            gates.extend(dict(dataset=ds,seed=c.seed,**row) for row in layers)
            probes.extend(dict(dataset=ds,seed=c.seed,**row) for row in tests)
            print(ds,c.seed,'validation and ranking verified. delta vs constant',tests[1]['original_minus_altered'])
    pd.DataFrame(gates).to_csv(root/'residual_gates.csv',index=False)
    pd.DataFrame(probes).to_csv(root/'interventions.csv',index=False)


if __name__=='__main__':
    main()

