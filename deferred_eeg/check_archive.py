"""Verify archive CRCs, import only eegN.edf and compare durations to expert A."""
import sys,zipfile,hashlib,re,os,shutil
from pathlib import Path
import pandas as pd
import pyedflib
archive,root=map(Path,sys.argv[1:3])
labels=root/'annotations_2017_A_fixed.csv'
ann=pd.read_csv(labels)
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'md5').hexdigest()
rows=[]
with zipfile.ZipFile(archive) as z:
    assert sum(i.file_size for i in z.infolist())<10**10
    for i in z.infolist():
        name=Path(i.filename).name
        m=re.fullmatch(r'eeg([1-9][0-9]?)\.edf',name,re.I)
        if not m:
            with z.open(i) as f:
                if name==labels.name:print('Identical annotation CSV:',f.read()==labels.read_bytes(),flush=True)
                else:
                    while f.read(1048576):pass
            continue
        k=int(m[1])
        assert str(k) in ann
        p=root/f'eeg{k}.edf'
        tmp=p.with_suffix('.partial')
        with z.open(i) as src,tmp.open('wb') as dest:shutil.copyfileobj(src,dest,1048576)
        checksum=digest(tmp)
        if p.exists():
            assert checksum==digest(p),p
            tmp.unlink()
        else:tmp.rename(p)
        with p.open('rb') as src:header=src.read(5632)
        channels=' '.join(header[j:j+16].decode().strip().split()[1].split('-')[0] for j in range(256,256+19*16,16))
        source=p
        if header[192:197]==b'EDF+C' and b'EDF Annotations' not in header:
            assert int(header[252:256])==21 and int(header[184:192])==5632
            assert p.stat().st_size==5632+int(header[236:244])*21*256*2
            source=root/'compatible'/p.name
            source.parent.mkdir(exist_ok=True)
            shutil.copyfile(p,source)
            with source.open('r+b') as out:
                out.seek(192)
                out.write(b' '*44)
        with pyedflib.EdfReader(str(source)) as f:
            for c in range(f.signals_in_file):
                assert len(f.readSignal(c,0,256))==256
                assert len(f.readSignal(c,int(f.getNSamples()[c])-256,256))==256
            rate=f.getSampleFrequencies()
            a=ann[str(k)].dropna()
            rows.append(dict(recording=k,eeg_order=channels,header_copy=source!=p,md5=checksum,channels=f.signals_in_file,all_256Hz=bool((rate==256).all()),duration_s=f.file_duration,labels_s=len(a),difference_s=f.file_duration-len(a),positive_s=int(a.sum()),samples=f.getNSamples()[0]))
        if len(rows)%10==0:print(len(rows),flush=True)
df=pd.DataFrame(rows).sort_values('recording')
df.to_csv(root/'recording_audit.csv',index=False)
print('Missing',set(range(1,80))-set(df.recording),'duplicates',df.recording.duplicated().sum())
print(df.groupby(['channels','all_256Hz','difference_s']).size(),df.duration_s.sum()/3600)
