"""Diagnostic pilot, evaluated on the same splits. No independent selection set."""
from eeg import *
X,y,splits=pilot(Path(sys.argv[1]))
rows=[]
for k,(i,j) in enumerate(splits):
    x=t.tensor((X-X[i].mean((0,1)))/(X[i].std((0,1))+1e-8),dtype=t.float)
    for n in (64,160):
        for scale in (1.,.2,.05):
            t.manual_seed(k)
            start=clock()
            m=Cell(32,1,f'E_{n}_0.9_0.1')
            m.U.mul_(scale)
            setup=clock()-start
            def states(a):
                h=a.new_zeros(len(a),n)
                hs=[]
                for v in a.unbind(1):
                    h=t.tanh(v@m.U+h@m.W+m.b)
                    hs.append(h)
                return t.stack(hs)
            start=clock()
            H=states(x[i])
            encode=clock()-start
            V=states(x[j])
            for pooling in ['last','mean']:
                def pool(h):return h[-1] if pooling=='last' else h.mean(0)
                start=clock()
                A=pool(H).double()
                mu=A.mean(0)
                A=A-mu
                Y=t.tensor(y[i],dtype=t.double)
                w=t.linalg.solve(A.T@A+1e-3*t.eye(n),A.T@(Y-Y.mean()))
                m.out.weight.data.copy_(w[None])
                m.out.bias.data.copy_((Y.mean()-mu@w).view(1))
                fit=setup+encode+clock()-start
                with t.inference_mode():
                    s=m.out(pool(V)).flatten().numpy()
                    latency=[]
                    for _ in range(22):
                        start=clock()
                        m.out(pool(states(x[:1])))
                        latency.append(1000*(clock()-start))
                rows.append(dict(fold=k,width=n,scale=scale,pooling=pooling,auc=roc_auc_score(y[j],s),
                    acc=accuracy_score(y[j],s>=.5),seconds=fit,ms=np.median(latency[1:]),
                    saturation=float((V.abs()>.99).float().mean())))
df=pd.DataFrame(rows)
df.to_csv('pilot_sensitivity.csv',index=False)
print(df.groupby(['width','scale','pooling'])[['auc','saturation']].mean())
