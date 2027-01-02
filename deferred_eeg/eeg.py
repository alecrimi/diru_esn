"""Supply either the Kaggle 5s HDF5 for the pilot or a directory of original EDFs."""
from bench import *
from pathlib import Path
from scipy.signal import butter,filtfilt,resample
from sklearn.model_selection import StratifiedKFold,LeaveOneGroupOut
from sklearn.metrics import accuracy_score,balanced_accuracy_score

def pilot(path):
    import h5py
    with h5py.File(path) as f:
        a=f['FINAL.mtx'][:].reshape(-1,320,20)
    assert np.all(np.ptp(a[:,:,19],axis=1)==0)
    # Remove repeated clips before splitting. Use central three seconds.
    _,i=np.unique(a[:,:,:18],axis=0,return_index=True)
    a=a[np.sort(i)]
    x=np.diff(a[:,64:256,:18],axis=2)[:,:,[1,2,3,4,11,12,7,8]]
    x=(x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8)
    # log power in four passbands compatible with 64 Hz
    features=[]
    for lo,hi in [(.5,4),(4,8),(8,13),(13,30)]:
        v=filtfilt(*butter(4,[lo,hi],fs=64,btype='band'),x,axis=1)
        features.append(np.stack([np.log(1e-8+(v[:,j:j+32]**2).mean(1)) for j in range(0,161,16)],1))
    y=a[:,0,-1]
    return np.concatenate(features,2),y,StratifiedKFold(5,shuffle=True,random_state=42).split(x,y)

def original(path,aligned=False):
    import pyedflib
    ann=pd.read_csv(path/'annotations_2017_A_fixed.csv',header=0 if aligned else None)
    X,Y,G=[],[],[]
    for k in range(1,80):
        source=path/'compatible'/f'eeg{k}.edf'
        if not source.exists():source=path/f'eeg{k}.edf'
        with pyedflib.EdfReader(str(source)) as f:
            assert f.getSampleFrequency(0)==256
            x=np.stack([f.readSignal(i) for i in range(14)])
        x=np.diff(filtfilt(*butter(4,[.5,50],fs=256,btype='band'),x),axis=0)[[1,2,3,4,11,12,7,8]]
        x=((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8))[:,:15417]
        a=ann.iloc[:15417,k-1].to_numpy()
        if aligned:a=np.repeat(a,256)[:x.shape[1]]
        for j in range(0,len(a)-768,192):
            w=x[:,j:j+768]
            bands=[resample(filtfilt(*butter(4,[lo,hi],fs=256,btype='band'),w),11,axis=1).T
                   for lo,hi in [(.5,4),(4,8),(8,13),(13,30),(30,50)]]
            X.append(np.concatenate(bands,1))
            Y.append(a[j:j+768].sum()>384)
            G.append(k)
    return np.array(X),np.array(Y,float),LeaveOneGroupOut().split(X,Y,G)

if __name__=='__main__':
    path=Path(sys.argv[1])
    mode=sys.argv[2] if path.is_dir() else 'pilot'
    assert mode in ('pilot','literal','aligned')
    X,y,splits=pilot(path) if mode=='pilot' else original(path,mode=='aligned')
    print(X.shape,y.sum(),flush=True)
    for k,(i,j) in enumerate(splits):
        if len(sys.argv)>3 and k!=int(sys.argv[3]):continue
        mu=X[i].mean((0,1))
        sd=X[i].std((0,1))+1e-8
        data=[t.tensor(a,dtype=t.float) for a in ((X[i]-mu)/sd,y[i,None],(X[j]-mu)/sd,y[j,None])]
        rows=[]
        for name in names:
            row,s=run(data,name,k,10 if mode=='pilot' else 40,True)
            if np.unique(y[j]).size==2:
                row.update(auc=roc_auc_score(y[j],s),ap=average_precision_score(y[j],s),
                           bal=balanced_accuracy_score(y[j],s>=.5))
            row.update(acc=accuracy_score(y[j],s>=.5),positive=y[j].sum(),n=len(j))
            rows.append(row)
            pd.DataFrame(dict(index=j,label=y[j],score=s,model=name)).to_csv(f'{mode}{k}_scores.csv',index=False,mode='w' if len(rows)==1 else 'a',header=len(rows)==1)
        pd.DataFrame(rows).to_csv(f'{mode}{k}.csv',index=False)
