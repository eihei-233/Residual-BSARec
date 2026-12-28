"""Full-catalog experiment runner for ReChorus. Paths relative to the repository."""
import argparse, json, time, copy, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from helpers.SeqReader import SeqReader
from helpers.BaseRunner import BaseRunner
from models.sequential.BSARec import BSARec
from models.sequential.SASRec import SASRec
from models.sequential.GRU4Rec import GRU4Rec
from models.sequential.TiSASRec import TiSASRec

ROOT = Path(__file__).resolve().parents[1]
BASE = {c.__name__:c for c in [SASRec, GRU4Rec, TiSASRec]}
BSA = {'BSARec':'fixed','Adaptive':'adaptive','Global':'global','Attn':'fixed','Freq':'fixed',
       'Residual':'residual'}


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def samples(reader, n, device, cap, seed, include_empty=False):
    # Latest n training events, all prefixes (omit the empty prefix for recurrent baselines).
    buckets = [[],[],[]]
    for uid, seq in sorted(reader.user_his.items()):
        items, times = np.asarray(seq,dtype=np.int64).T
        end = len(seq)-2
        start = max(0,end-n)
        for i in range(start+int(not include_empty),end):
            buckets[0].append((uid,i,start))
        buckets[1].append((uid,end,max(0,end-n)))
        buckets[2].append((uid,end+1,max(0,end+1-n)))
    for j, phase in enumerate(['train','dev','test']):
        df = reader.data_df[phase]
        if j:
            assert (df.position.to_numpy() == np.array([x[1] for x in buckets[j]])).all()
    if cap and cap<len(buckets[0]):
        idx = np.random.default_rng(seed).choice(len(buckets[0]),cap,replace=False)
        buckets[0] = [buckets[0][i] for i in idx]
    cache = {u:np.asarray(seq,dtype=np.int64) for u,seq in reader.user_his.items()}
    data = []
    for phase, rows in enumerate(buckets):
        h = np.zeros((len(rows),n,2),dtype=np.int64)
        meta = np.ones((len(rows),5),dtype=np.int64)
        seen = np.zeros((len(rows),reader.n_items),dtype=bool) if phase else None
        for j,(u,i,start) in enumerate(rows):
            seq = cache[u]
            h[j,:i-start] = seq[start:i]
            meta[j] = [u,i-start,seq[i,0],i,1]
            if seen is not None:
                seen[j,0]=True
                seen[j,seq[:i,0]]=True
                assert not seen[j,seq[i,0]]
        gaps = np.diff(h[:,:,1],axis=1)
        meta[:,4] = np.where(gaps>0,gaps,2**32-1).min(axis=1)
        tensors = [torch.as_tensor(x,device=device) for x in (h,meta)]
        if phase:
            tensors.append(torch.as_tensor(seen,device=device))
        data.append(tensors)
    return data


def build(name, reader, conf):
    cls = BASE.get(name,BSARec)
    cfg = SimpleNamespace(**vars(conf))
    cfg.fusion = BSA.get(name,'fixed')
    if name in ('Attn','Freq'):
        cfg.alpha = float(name=='Freq')
    # TiSASRec's stock initializer scans held-out timestamps. Only use the training split.
    if name=='TiSASRec':
        reader = copy.copy(reader)
        reader.all_df = reader.data_df['train']
    return cls(cfg,reader).to(cfg.device)


def batches(data, bs, order=None):
    h, meta, *_ = data
    for start in range(0,len(h),bs):
        idx = slice(start,start+bs) if order is None else order[start:start+bs]
        hist, m = h[idx], meta[idx]
        yield idx, dict(history_items=hist[:,:,0], history_times=hist[:,:,1],
                        user_id=m[:,0], lengths=m[:,1], item_id=m[:,2:3],
                        user_min_intervals=m[:,4], batch_size=len(m),full_catalog=True)


def scores(model, batch):
    out = model(batch)
    return out.get('logits',out['prediction']),out.get('gates')


def metrics(ranks):
    return {f'{key}@{k}':float(np.mean((ranks<=k) / (np.log2(ranks+1) if key=='NDCG' else 1)))
            for k in [5,10,20] for key in ['HR','NDCG']}


class CatalogRunner(BaseRunner):
    def __init__(self, conf, data):
        self.conf, self.data = conf, data

    @torch.no_grad()
    def rank(self,model,phase):
        model.eval()
        data = self.data[phase]
        ranks, weights = [], []
        for idx,b in batches(data,self.conf.batch):
            pred, gate = scores(model,b)
            pred.masked_fill_(data[2][idx],-torch.inf)
            target = pred.gather(1,b['item_id'])
            ranks.append((pred>=target).sum(1))
            if gate is not None:
                weights.append(gate)
        ranks = torch.cat(ranks).cpu().numpy()
        assert ranks.min()>=1
        df = pd.DataFrame(data[1][:,[0,3]].cpu().numpy(),columns=['uid','history'])
        df['rank'] = ranks
        if weights:
            for i,a in enumerate(torch.cat(weights).cpu().numpy().T):
                df[f'alpha{i+1}'] = a
        return metrics(ranks),df

    def run(self,name,reader,folder):
        c = self.conf
        seed_all(c.seed)
        model = build(name,reader,c)
        opt = torch.optim.Adam(model.parameters(),lr=c.lr)
        seed_all(c.seed)
        gen = torch.Generator().manual_seed(c.seed)
        best, history = -1, []
        checkpoint = folder/(name+'.pt')
        t = time.monotonic()
        for epoch in range(1,c.epochs+1):
            model.train()
            train = self.data[0]
            n = len(train[0])
            order = torch.randperm(n,generator=gen).to(c.device)
            total = torch.zeros((),device=c.device)
            for _,b in batches(train,c.batch,order):
                opt.zero_grad(set_to_none=True)
                logits,_ = scores(model,b)
                loss = cross_entropy(logits,b['item_id'][:,0])
                loss.backward()
                opt.step()
                total += loss.detach()*b['batch_size']
            dev,_ = self.rank(model,1)
            value = dev['NDCG@20']
            avg = total.item()/n
            if not np.isfinite(avg):
                raise FloatingPointError(name)
            history.append(dict(epoch=epoch,loss=avg,**dev))
            pd.DataFrame(history).to_csv(folder/(name+'_dev.csv'),index=False)
            print(c.dataset,c.seed,name,epoch,round(avg,5),round(value,6),round(time.monotonic()-t,2),flush=True)
            if value>best:
                torch.save(model.state_dict(),checkpoint)
                best,best_epoch = value,epoch
            if epoch-best_epoch>=c.patience:
                break
        model.load_state_dict(torch.load(checkpoint,map_location=c.device,weights_only=True))
        test,details = self.rank(model,2)
        details.to_csv(folder/(name+'_test.csv'),index=False)
        result = dict(dataset=c.dataset,seed=c.seed,model=name,train=n,users=len(details),
                      params=model.count_variables(),best_epoch=best_epoch,dev_ndcg20=best,
                      seconds=round(time.monotonic()-t,2),**test)
        (folder/(name+'.json')).write_text(json.dumps(result,indent=2))
        print('test',test,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',default=['Grocery','ML1M'],choices=['Grocery','ML1M'])
    p.add_argument('--models',nargs='+',choices=list(BASE)+list(BSA),default=['BSARec','Adaptive','Global','GRU4Rec','SASRec','TiSASRec','Attn','Freq'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='results/pilot')
    p.add_argument('--paper',action='store_true',help='N=50, D=64 and dataset-dependent settings')
    p.add_argument('--include-empty',action='store_true',help='author training prefixes, BSA variants only')
    p.add_argument('--resume',action='store_true')
    for key,val in dict(epochs=3,patience=10,batch=256,threads=6,cap=0,width=16,length=10).items():
        p.add_argument('--'+key,type=int,default=val)
    a = p.parse_args()
    if a.include_empty and any(m in BASE for m in a.models):
        p.error('Empty histories unsupported by these baselines')
    torch.set_num_threads(a.threads)
    for ds in a.datasets:
        ml = ds=='ML1M'
        c = SimpleNamespace(**vars(a),dataset='BSA_'+ds,path=str(ROOT/'data'),sep='\t',
            model_path='',buffer=0,num_neg=1,test_all=1,objective='ce',time_max=512,
            history_max=50 if a.paper else a.length,emb_size=64 if a.paper else a.width,
            hidden_size=64 if a.paper else a.width,num_layers=2,num_heads=4 if ml else 1,
            alpha=.3 if ml else .7,c=9 if ml and a.paper else (5 if ml or a.paper else 3),
            dropout=.5 if a.paper else .2,lr=.0005 if a.paper else .001)
        reader = SeqReader(c)
        for seed in a.seeds:
            c.seed = seed
            folder = ROOT/a.out/ds/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            config = dict(vars(c),torch_version=torch.__version__)
            for key in ['path','resume','models','datasets','seeds']:
                config.pop(key)
            cfgfile = folder/'config.json'
            if cfgfile.exists() and json.loads(cfgfile.read_text())!=config:
                raise ValueError('Config changed, choose a new --out directory')
            cfgfile.write_text(json.dumps(config,indent=2))
            data = samples(reader,c.history_max,c.device,a.cap,seed,a.include_empty)
            runner = CatalogRunner(c,data)
            for name in a.models:
                if a.resume and (folder/(name+'.json')).exists():
                    continue
                runner.run(name,reader,folder)
            del runner,data


if __name__=='__main__':
    main()

