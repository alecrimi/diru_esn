"""Python 3. Run python prepare_edf.py eeg1.edf or pass a folder of EDFs.
Upload every resulting ZIP. Reassemble with python prepare_edf.py --join folder.
Only process trusted local files. Originals are never modified.
"""
import sys,hashlib,json,zipfile
from pathlib import Path
CHUNK=25*1024**2

def split(path):
    digest=hashlib.sha256()
    parts=[]
    with path.open('rb') as src:
        while data:=src.read(CHUNK):
            digest.update(data)
            parts.append(data)
    for i,chunk in enumerate(parts,1):
        out=path.with_name(f'{path.name}.{i:03}.zip')
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
            z.writestr('metadata.json',json.dumps(dict(name=path.name,index=i,total=len(parts),sha256=digest.hexdigest())))
            z.writestr('chunk.bin',chunk)
        print(out,out.stat().st_size)

def join(root):
    groups={}
    for path in root.rglob('*.zip'):
        with zipfile.ZipFile(path) as z:
            if 'metadata.json' not in z.namelist() or 'chunk.bin' not in z.namelist():continue
            meta=json.loads(z.read('metadata.json'))
            name=meta['name']
            if Path(name).name!=name or not name.lower().endswith('.edf'):raise ValueError(name)
            groups.setdefault((name,meta['sha256'],meta['total']),{})[meta['index']]=path
    for (name,digest,total),parts in groups.items():
        if sorted(parts)!=list(range(1,total+1)):
            print('Incomplete',name,sorted(parts));continue
        data=bytearray()
        for i in range(1,total+1):
            with zipfile.ZipFile(parts[i]) as z:
                if z.getinfo('chunk.bin').file_size>CHUNK:raise ValueError('Oversize part')
                data.extend(z.read('chunk.bin'))
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError(name)
        out=root/name
        if not out.exists():
            with out.open('xb') as f:f.write(data)
        if hashlib.sha256(out.read_bytes()).hexdigest()!=digest:raise ValueError('Existing file differs')
        print('Verified',out)
if __name__=='__main__':
    if len(sys.argv)<2: print(__doc__)
    elif sys.argv[1]=='--join':join(Path(sys.argv[2]))
    else:
        for arg in sys.argv[1:]:
            p=Path(arg)
            for path in (sorted(p.glob('*.[eE][dD][fF]')) if p.is_dir() else [p]):split(path)
