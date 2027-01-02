"""python bundle_eeg.py /path/to/edf_folder [--prefix]
Default saves lossless EDF ZIP for one shared link. --prefix saves the repository's
short-window features only, for one chat upload. Requires numpy scipy pyedflib.
"""
import argparse,zipfile,hashlib
from pathlib import Path

def features(path):
    import numpy as np,pyedflib
    from scipy.signal import butter,filtfilt,resample
    with pyedflib.EdfReader(str(path)) as f:
        if not all(f.getSampleFrequency(i)==256 for i in range(14)):
            raise ValueError(f'Unexpected sampling rate in {path.name}')
        duration=f.file_duration
        x=np.stack([f.readSignal(i) for i in range(14)])
    x=np.diff(filtfilt(*butter(4,[.5,50],fs=256,btype='band'),x),axis=0)[[1,2,3,4,11,12,7,8]]
    x=((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8))[:,:15417]
    windows=[]
    for j in range(0,15417-768,192):
        w=x[:,j:j+768]
        bands=[resample(filtfilt(*butter(4,[lo,hi],fs=256,btype='band'),w),11,axis=1).T
               for lo,hi in [(.5,4),(4,8),(8,13),(13,30),(30,50)]]
        windows.append(np.concatenate(bands,1))
    X=np.asarray(windows,dtype='float32')
    if X.shape!=(77,11,40) or not np.isfinite(X).all():raise ValueError(path.name)
    return X,duration

def bundle(root,ids,prefix):
    files=[root/f'eeg{i}.edf' for i in ids]
    missing=[p.name for p in files if not p.is_file()]
    if missing:raise FileNotFoundError(', '.join(missing))
    if prefix:
        import numpy as np
        items=[]
        for p in files:
            print(p.name,flush=True)
            items.append(features(p))
        X,seconds=zip(*items)
        with open('helsinki_prefix.zip','xb') as f:
            np.savez_compressed(f,X=np.stack(X),seconds=seconds,ids=list(ids),starts=np.arange(0,15417-768,192))
    else:
        with zipfile.ZipFile('helsinki_edfs.zip','x',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            hashes=[]
            for p in files:
                print(p.name,flush=True)
                z.write(p,p.name)
                hashes.append(hashlib.md5(p.read_bytes()).hexdigest()+'  '+p.name)
            z.writestr('MD5SUMS.txt','\n'.join(hashes))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    a.add_argument('--prefix',action='store_true')
    args=a.parse_args()
    bundle(args.folder,range(1,80),args.prefix)
