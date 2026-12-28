"""Compare every prepared example with an independent chronological reconstruction."""
import numpy as np
import pandas as pd
from train_fully import settings,SeqReader,samples,ROOT


def check(ds):
    cfg=settings(ds,42,'cpu')
    reader=SeqReader(cfg)
    sets=samples(reader,50,'cpu',0,42,True)
    train,dev,test=[pd.read_csv(ROOT/'data'/cfg.dataset/(phase+'.csv'),sep='\t')
                    for phase in ['train','dev','test']]
    byuser=train.sort_values(['user_id','time'],kind='stable').groupby('user_id')
    v=dev.set_index('user_id').sort_index()
    t=test.set_index('user_id').sort_index()
    assert v.index.is_unique and v.index.equals(t.index)
    ix=0
    samples_t=sets[0][1].numpy()
    h=sets[0][0][:,:,0].numpy()
    val=sets[1][0][:,:,0].numpy()
    tst=sets[2][0][:,:,0].numpy()
    mask1=sets[1][2].numpy()
    mask2=sets[2][2].numpy()
    d1=sets[1][1].numpy()
    d2=sets[2][1].numpy()
    for row,(uid,frame) in enumerate(byuser):
        assert v.index[row]==uid
        full=frame.item_id.to_numpy()
        seq=full[-50:]
        n=len(seq)
        expected=np.tril(np.broadcast_to(seq,(n,n)),k=-1)
        assert (h[ix:ix+n,:n]==expected).all() and not h[ix:ix+n,n:].any()
        assert (samples_t[ix:ix+n,0]==uid).all() and (samples_t[ix:ix+n,1]==np.arange(n)).all()
        assert (samples_t[ix:ix+n,2]==seq).all()
        ix+=n
        a,b=v.item_id.iat[row],t.item_id.iat[row]
        assert d1[row,2]==a and d2[row,2]==b
        assert (val[row,:n]==seq).all() and not val[row,n:].any()
        seq2=np.append(seq,a)[-50:]
        assert (tst[row,:len(seq2)]==seq2).all() and not tst[row,len(seq2):].any()
        assert mask1[row,0] and mask1[row,full].all() and mask1[row].sum()==len(full)+1
        assert mask2[row,0] and mask2[row,full].all() and mask2[row,a] and mask2[row].sum()==len(full)+2
        assert not mask1[row,a] and not mask2[row,b]
    assert ix==len(h) and len(t)==len(val)==len(tst)
    print('PASS',ds,'prefixes',ix,'empty',len(v),'dev/test each',len(t),'items',reader.n_items-1)


if __name__=='__main__':
    for dataset in ['Grocery','ML1M']:
        check(dataset)

