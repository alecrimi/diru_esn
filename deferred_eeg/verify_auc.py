"""Recompute the two reported five-fold means directly from held-out scores."""
import pandas as pd
from sklearn.metrics import roc_auc_score
rows=[]
for i in range(5):
    df=pd.read_csv(f'pilot{i}_scores.csv')
    for m in ['D4','block4']:
        s=df[df.model==m]
        a=roc_auc_score(s.label,s.score)
        reported=pd.read_csv(f'pilot{i}.csv').set_index('model').loc[m,'auc']
        assert abs(a-reported)<1e-10
        rows.append(dict(fold=i,model=m,clips=len(s),positives=int(s.label.sum()),auc=a))
out=pd.DataFrame(rows)
out.to_csv('pilot_auc_check.csv',index=False)
print(out.groupby('model').auc.mean())
