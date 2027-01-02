"""Pass the uploaded annotations CSV. No signal data are required."""
from pathlib import Path
import pandas as pd,sys,hashlib
path=Path(sys.argv[1])
a=pd.read_csv(path)
assert list(a.columns)==list(map(str,range(1,80)))
assert a.stack().isin([0,1]).all()
assert not (a.isna().cummax() & a.notna()).any().any()
audit=pd.DataFrame(dict(recording=a.columns,seconds=a.count(),positive_seconds=a.sum().astype(int),
                        positive_first_minute=a.iloc[:60].sum().astype(int)))
audit.to_csv(Path(__file__).with_name('annotation_audit.csv'),index=False)
print(hashlib.sha256(path.read_bytes()).hexdigest(),a.shape,(a.sum()>0).sum(),(a.iloc[:60].sum()>0).sum())
