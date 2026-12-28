"""Multi-seed GPU experiment. Checkpoints and reports are scoped to dataset/seed/model."""
import argparse
import gc
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from run_bsa import ROOT, SeqReader, CatalogRunner, samples, seed_all, build, scores, batches

NAMES = ['Residual','BSARec','Adaptive','Global','Attn','Freq','GRU4Rec','SASRec']


def settings(ds,seed,device='cuda',graph=True,amplitude=0.5):
    ml = ds == 'ML1M'
    return SimpleNamespace(
        dataset='BSA_'+ds, seed=seed, path=str(ROOT/'data'), sep='\t',
        device=device, model_path='', buffer=0, num_neg=1, test_all=1,
        history_max=50, emb_size=64, hidden_size=64, num_layers=2, num_heads=4 if ml else 1,
        alpha=.3 if ml else .7, c=9 if ml else 5, gate_lambda=amplitude, time_max=512,
        dropout=.5, objective='ce', batch=256, lr=.0005, epochs=200, patience=10,
        include_empty=True, graph=graph, betas=[.9,.999], weight_decay=0., precision='float32')


def atomic_save(obj,path):
    tmp = path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)


def atomic_text(txt,path):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(txt,encoding='utf-8')
    tmp.replace(path)


class Step:
    """CUDA Graph replay for full batches. The final partial batch always runs eagerly."""
    def __init__(self,model,train,c):
        self.model,self.train,self.cfg = model,train,c
        self.opt=torch.optim.Adam(model.parameters(),lr=c.lr,betas=tuple(c.betas),
                                  weight_decay=c.weight_decay,capturable=True,fused=True)
        self.indices=torch.empty(c.batch,device=c.device,dtype=torch.long)
        self.graph=None
        self.steps=0
        self.total=torch.zeros((),device=c.device)

    def update(self,idx):
        self.opt.zero_grad(set_to_none=True)
        h,m=self.train[0][idx],self.train[1][idx]
        b=dict(history_items=h[:,:,0],history_times=h[:,:,1],lengths=m[:,1],item_id=m[:,2:3],
               user_min_intervals=m[:,4],batch_size=len(idx),user_id=m[:,0],full_catalog=True)
        pred,_=scores(self.model,b)
        loss=F.cross_entropy(pred,m[:,2])
        loss.backward()
        self.opt.step()
        self.total.add_(loss.detach(),alpha=len(idx))

    def batch(self,idx):
        if not self.cfg.graph or len(idx)!=self.cfg.batch or self.steps<5:
            self.update(idx)
        else:
            self.indices.copy_(idx)
            if self.graph is None:
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                    self.update(self.indices)
            self.graph.replay()
        self.steps+=1

    def epoch(self,order):
        self.model.train()
        self.total.zero_()
        for idx in order.split(self.cfg.batch):
            self.batch(idx)
        val=self.total.item()/len(order)
        if not math.isfinite(val):
            raise FloatingPointError('Nonfinite training loss')
        return val


def graph_test(reader,c,data,name):
    # Match both the update count and results on different batches, including a tail.
    # Disable dropout for the paired numerical check; training uses the regular dropout.
    idx=torch.randperm(len(data[0][0]),generator=torch.Generator().manual_seed(11))[:256*9+121].cuda()
    states=[]
    for capture in (False,True):
        cfg=SimpleNamespace(**vars(c))
        cfg.graph=capture
        cfg.dropout=0.
        seed_all(42)
        model=build(name,reader,cfg)
        engine=Step(model,data[0],cfg)
        losses=[engine.epoch(idx),engine.epoch(idx.flip(0))]
        assert next(iter(engine.opt.state.values()))['step'].item()==20
        states.append((losses,torch.cat([p.detach().flatten() for p in model.parameters()]).cpu()))
        del engine,model
    diff=float((states[0][1]-states[1][1]).abs().max())
    print(name,'capture check',states[0][0],states[1][0],'max_abs',diff,flush=True)
    np.testing.assert_allclose(states[0][0],states[1][0],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(states[0][1],states[1][1],atol=2e-4,rtol=1e-4)


class Fit(CatalogRunner):
    def run(self,name,reader,folder):
        c=self.conf
        best_file=folder/(name+'.pt')
        restart=folder/(name+'.resume.pt')
        done=folder/(name+'.json')
        if done.exists():
            assert best_file.exists() and (folder/(name+'_test.csv')).exists()
            return
        torch.cuda.reset_peak_memory_stats()
        seed_all(c.seed)
        model=build(name,reader,c)
        n=len(self.data[0][0])
        step=Step(model,self.data[0],c)
        seed_all(c.seed)
        gen=torch.Generator().manual_seed(c.seed)
        best,best_ep,elapsed,hist=-1.,0,0.,[]
        if restart.exists():
            state=torch.load(restart,map_location='cpu',weights_only=True)
            model.load_state_dict(state['weights'])
            step.opt.load_state_dict(state['adam'])
            gen.set_state(state['order'])
            torch.cuda.set_rng_state(state['cuda'])
            hist=state['history']
            best,best_ep,elapsed=state['best'],state['best_ep'],state['elapsed']
            atomic_save(state['best_weights'],best_file)
            del state
        print('START',c.dataset,c.seed,name,'n=',n,'resume_epoch=',len(hist),flush=True)
        t=time.monotonic()
        for ep in range(len(hist)+1,c.epochs+1):
            if len(hist)-best_ep>=c.patience:
                break
            order=torch.randperm(n,generator=gen).to(c.device)
            loss=step.epoch(order)
            dev,_=self.rank(model,1)
            value=dev['NDCG@20']
            assert int(next(iter(step.opt.state.values()))['step'].item())==ep*math.ceil(n/c.batch)
            if value>best:
                best,best_ep=value,ep
                atomic_save(model.state_dict(),best_file)
            sec=elapsed+time.monotonic()-t
            hist.append(dict(epoch=ep,loss=loss,seconds=sec,best_epoch=best_ep,**dev))
            atomic_text(pd.DataFrame(hist).to_csv(index=False),folder/(name+'_dev.csv'))
            if ep%5==0 or ep==1 or ep-best_ep>=c.patience:
                atomic_save(dict(weights=model.state_dict(),adam=step.opt.state_dict(),
                            order=gen.get_state(),cuda=torch.cuda.get_rng_state(),history=hist,
                            best=best,best_ep=best_ep,elapsed=sec,
                            best_weights=torch.load(best_file,map_location='cpu',weights_only=True)),restart)
            print(c.dataset,c.seed,name,ep,round(loss,5),round(value,6),'best',best_ep,round(sec,1),flush=True)
        del step
        model.load_state_dict(torch.load(best_file,map_location=c.device,weights_only=True))
        check,_=self.rank(model,1)
        if abs(check['NDCG@20']-best)>1e-6:
            raise RuntimeError('Could not reproduce the best validation score')
        result,details=self.rank(model,2)
        atomic_text(details.to_csv(index=False),folder/(name+'_test.csv'))
        out=dict(dataset=c.dataset,seed=c.seed,model=name,train=n,users=len(details),
                 params=model.count_variables(),epochs_run=len(hist),best_epoch=best_ep,
                 stop='patience' if len(hist)-best_ep>=c.patience else 'limit',
                 dev_ndcg20=best,seconds=round(elapsed+time.monotonic()-t,2),
                 peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),**result)
        atomic_text(json.dumps(out,indent=2),done)
        restart.unlink(missing_ok=True)
        print('DONE',json.dumps(out),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    p.add_argument('--datasets',nargs='+',choices=['ML1M','Grocery'],default=['ML1M','Grocery'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--gate-lambda',type=float,default=.5)
    p.add_argument('--out',default='results/repeat')
    p.add_argument('--eager',action='store_true')
    p.add_argument('--check-graph',action='store_true')
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU experiment requires a CUDA build of PyTorch')
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    print(torch.__version__,torch.cuda.get_device_name(),a,flush=True)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        datasets={}
        for ds in a.datasets:
            c=settings(ds,a.seeds[0])
            reader=SeqReader(c)
            data=samples(reader,c.history_max,c.device,0,c.seed,True)
            datasets[ds]=(reader,data)
            if a.check_graph:
                for name in a.models:
                    graph_test(reader,c,data,name)
        if a.check_graph:
            return
        for seed in a.seeds:
            for name in a.models:
                for ds,(reader,data) in datasets.items():
                    c=settings(ds,seed,graph=not a.eager,amplitude=a.gate_lambda)
                    folder=ROOT/a.out/ds/str(seed)
                    folder.mkdir(parents=True,exist_ok=True)
                    args=dict(vars(c),gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__))
                    args.pop('path')
                    cfgfile=folder/'config.json'
                    if cfgfile.exists() and json.loads(cfgfile.read_text())!=args:
                        raise ValueError('Run configuration changed, use a new --out')
                    atomic_text(json.dumps(args,indent=2),cfgfile)
                    Fit(c,data).run(name,reader,folder)
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__=='__main__':
    main()

