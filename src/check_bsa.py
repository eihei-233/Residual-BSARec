"""Offline regression tests. Optionally compare with an external official BSARec checkout."""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from run_bsa import ROOT, build, seed_all, scores, metrics, BaseRunner, BASE
from models.sequential.BSARec import left_align_recent

torch.set_num_threads(2)
corpus = SimpleNamespace(n_users=4,n_items=73,
                         data_df={'train':pd.DataFrame(dict(user_id=[1,1],time=[2,3]))})
cfg = SimpleNamespace(device='cpu',model_path='',buffer=0,num_neg=1,dropout=0.5,test_all=1,
                      history_max=50,emb_size=64,hidden_size=64,num_heads=4,num_layers=2,
                      c=9,alpha=0.3,objective='ce',time_max=512)
lengths = torch.tensor([1,4,25,50])
hist = torch.arange(1,51).expand(4,-1)*(torch.arange(50)<lengths[:,None])
ids = left_align_recent(hist,lengths,50)
batch = dict(item_id=torch.tensor([[51,2],[55,6],[64,3],[71,9]]),history_items=hist,
             lengths=lengths,history_times=hist*3,user_min_intervals=lengths,batch_size=4)


def make(name):
    seed_all(42)
    return build(name,corpus,cfg).eval()


def tests():
    assert ids[1,-5:].tolist()==[0,1,2,3,4]
    assert torch.equal(ids[:2],left_align_recent(hist[:2,:4],lengths[:2],50))
    for name in list(BASE)+['BSARec','Adaptive','Global','Residual']:
        m = make(name)
        pred = m(batch)['prediction']
        all_scores,gate = scores(m,dict(batch,full_catalog=True))
        torch.testing.assert_close(pred,all_scores.gather(1,batch['item_id']))
        if gate is not None:
            torch.testing.assert_close(gate,torch.full_like(gate,.3))
            torch.testing.assert_close(pred,make('BSARec')(batch)['prediction'])
    m=make('Residual')
    out=m(dict(batch,full_catalog=True))
    m.loss(out).backward()
    for block in m.blocks:
        grad=block.gate.weight.grad
        assert torch.isfinite(grad).all() and grad.norm()>0
        with torch.no_grad():
            block.gate.weight.fill_(100)
            limits=torch.sigmoid(block.gate.anchor + torch.tensor([-.5,.5]))
            actual=block.gate(torch.tensor([[-1.]*64,[1.]*64])).flatten().sigmoid()
            torch.testing.assert_close(actual,limits)
            block.gate.amplitude.zero_()
    torch.testing.assert_close(m(batch)['prediction'],make('BSARec')(batch)['prediction'])
    assert torch.isfinite(m.encode(torch.zeros_like(ids))[0]).all()
    print('PASS: residual bounds, zero amplitude, empty history and gradients')
    m=make('Adaptive')
    m.train()
    out=m(batch)
    m.loss(out).backward()
    for layer in m.blocks:
        for w in [layer.sqrt_beta,layer.qkv.weight,layer.gate.weight]:
            assert torch.isfinite(w.grad).all() and w.grad.norm()>0
    # Last-step target must never enter the hidden representation.
    m.eval()
    x=m(dict(batch,full_catalog=True))['logits']
    torch.testing.assert_close(x,m(dict(batch,full_catalog=True,item_id=batch['item_id']+1))['logits'])
    p=np.random.default_rng(42).normal(size=(100,73))
    assert metrics((p>=p[:,:1]).sum(1))==BaseRunner.evaluate_method(p,[5,10,20],['HR','NDCG'])
    print('PASS: padding, scoring, gate initialization, gradients, target isolation, ReChorus metrics')


def parity(folder):
    sys.path.insert(0,str(folder))
    from model.bsarec import BSARecModel
    args=SimpleNamespace(item_size=73,hidden_size=64,max_seq_length=50,batch_size=4,
                         hidden_dropout_prob=.5,attention_probs_dropout_prob=.5,
                         initializer_range=.02,num_hidden_layers=2,num_attention_heads=4,
                         hidden_act='gelu',alpha=.3,c=9)
    seed_all(777)
    ref=BSARecModel(args).eval()
    dst=make('BSARec')
    def assign(target,source):
        target.load_state_dict(source.state_dict())
    with torch.no_grad():
        assign(dst.i_embeddings,ref.item_embeddings)
        assign(dst.position,ref.position_embeddings)
        assign(dst.norm,ref.LayerNorm)
        for b,r in zip(dst.blocks,ref.item_encoder.blocks):
            a,f,w=r.layer.attention_layer,r.layer.filter_layer,r.feed_forward
            for key in ('weight','bias'):
                getattr(b.qkv,key).copy_(torch.cat([getattr(t,key) for t in (a.query,a.key,a.value)]))
            b.sqrt_beta.copy_(f.sqrt_beta)
            for target,source in [(b.proj,a.dense),(b.norm_a,a.LayerNorm),(b.norm_f,f.LayerNorm),
                                  (b.ff[0],w.dense_1),(b.ff[2],w.dense_2),(b.norm_out,w.LayerNorm)]:
                assign(target,source)
    y=batch['item_id'][:,0]
    h=ref(ids)
    h2=dst.encode(ids)[0]
    l=ref.calculate_loss(ids,y,None,None,None)
    l2=dst.loss(dst(dict(batch,full_catalog=True)))
    l.backward()
    l2.backward()
    for label,a,b in [('hidden',h,h2),('logits',F.linear(h[:,-1],ref.item_embeddings.weight),
                       F.linear(h2[:,-1],dst.i_embeddings.weight)),('CE',l,l2),
                      ('embedding_grad',ref.item_embeddings.weight.grad,dst.i_embeddings.weight.grad),
                      ('beta_grad',ref.item_encoder.blocks[0].layer.filter_layer.sqrt_beta.grad,
                       dst.blocks[0].sqrt_beta.grad)]:
        print(label,'max_abs_error',float((a-b).detach().abs().max()))
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
    print('PASS: reference parity')
    data=folder/'data/ML-1M.txt'
    if data.exists():
        frame=pd.concat(pd.read_csv(ROOT/'data/BSA_ML1M'/(p+'.csv'),sep='\t')
                        for p in ['train','dev','test']).sort_values(['user_id','time'],kind='stable')
        seqs=[np.fromstring(r,sep=' ',dtype=int)[1:] for r in data.read_bytes().splitlines()]
        np.testing.assert_array_equal(frame.groupby('user_id').size(),list(map(len,seqs)))
        np.testing.assert_array_equal(pd.factorize(frame.item_id)[0]+1,np.concatenate(seqs))
        print('PASS: ML-1M sequences match up to item ID permutation:',len(seqs),len(frame))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference-src',type=Path)
    tests()
    ref=p.parse_args().reference_src
    if ref:
        parity(ref.resolve())

