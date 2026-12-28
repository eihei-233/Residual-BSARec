"""Build chronological ReChorus files for full-catalog next-item prediction."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ['user_id', 'item_id', 'time']
URL = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'


def download(url):
    response=requests.get(url,timeout=120)
    response.raise_for_status()
    return response.content


def ensure_grocery(src):
    """Use ReChorus's published split at a pinned revision or local copies."""
    base = 'https://raw.githubusercontent.com/THUwangcy/ReChorus/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food/'
    checks = {
        'train.csv': '75847958fbcfec35dd0a20bda43432c22a5d7e5b5fe571fef0b25ff580b475f4',
        'dev.csv': '39a17a018a883991cce4404a0e9d38bc7f1fda09fb8fafabd3b3e5811fdb9c80',
        'test.csv': '3e0ac1cf6acc4e4a96964e7334a0a2f592097197ad36f25dc6b336154f834aa4',
    }
    src.mkdir(parents=True,exist_ok=True)
    for name,digest in checks.items():
        path=src/name
        if path.exists():
            buf=path.read_bytes()
        else:
            print('Download',name,flush=True)
            buf=download(base+name)
        if hashlib.sha256(buf.replace(b'\r\n',b'\n')).hexdigest()!=digest:
            raise ValueError('Unexpected file content: '+str(path))
        if not path.exists():
            path.write_bytes(buf)


def prepare(archive):
    src = ROOT / 'data/Grocery_and_Gourmet_Food'
    ensure_grocery(src)
    parts = ['train', 'dev', 'test']
    g = [pd.read_csv(src / (p+'.csv'), sep='\t', usecols=KEY) for p in parts]
    raw = Path(archive).read_bytes() if archive else download(URL)
    expected=json.loads((ROOT/'results/converged/ML1M/data_info.json').read_text())['archive_sha256']
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('Unexpected MovieLens archive. Check the download and version.')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        lines = z.read('ml-1m/ratings.dat').decode('ascii').replace('::', '\t')
    x = pd.read_csv(io.StringIO(lines), sep='\t', names=['user_id','item_id','rating','time'])[KEY]
    assert len(x) == 1000209
    while True:
        size = len(x)
        for key in KEY[:2]:
            x = x.loc[x.groupby(key)[key].transform('size') >= 5].copy()
        if len(x) == size:
            break
    for key in KEY[:2]:
        x[key] = pd.factorize(x[key], sort=True)[0]+1
    x = x.sort_values(['user_id','time'], kind='stable')
    rev = x.groupby('user_id').cumcount(ascending=False)
    for ds, frames in [('Grocery',g), ('ML1M',[x[rev>=2],x[rev==1],x[rev==0]])]:
        folder = ROOT / 'data' / ('BSA_'+ds)
        folder.mkdir(exist_ok=True)
        df = pd.concat(frames)
        assert not df.duplicated(KEY[:2]).any()
        assert not (df.groupby('user_id').time.diff() < 0).any()
        assert all(len(f)==df.user_id.nunique()==f.user_id.nunique() for f in frames[1:])
        assert df.item_id.nunique()==df.item_id.max()
        info = dict(users=df.user_id.nunique(),items=df.item_id.nunique(),events=len(df),
                    same_time_pairs=int(df.groupby('user_id').time.diff().eq(0).sum()))
        if ds=='ML1M':
            info['archive_sha256']=hashlib.sha256(raw).hexdigest()
        for phase, f in zip(parts, frames):
            dest = folder / (phase+'.csv')
            f.sort_values(['time','user_id'],kind='stable').to_csv(dest,index=False,sep='\t',lineterminator='\n')
            info[phase] = [len(f),hashlib.sha256(dest.read_bytes()).hexdigest()]
        print(ds,info)
        (folder/'info.json').write_text(json.dumps(info,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', help='local ml-1m.zip, otherwise download from GroupLens')
    prepare(p.parse_args().archive)

