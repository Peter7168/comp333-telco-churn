import warnings; warnings.filterwarnings('ignore')
src=open('model.py').read().split("Xtr,Xte,ytr,yte")[0]; exec(src)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score
mk=lambda:make_pipeline(pre(0,0),HistGradientBoostingClassifier(learning_rate=0.1,max_leaf_nodes=15,max_iter=200,class_weight='balanced',random_state=0))
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
m=mk().fit(Xtr,ytr); s=m.predict_proba(Xte)[:,1]; pr=(s>=0.57).astype(int); yt=yte.values
print('test F1',round(f1_score(yt,pr),3)); print('CM [[TN FP][FN TP]]',confusion_matrix(yt,pr).tolist())
rng=np.random.default_rng(0); bs=[f1_score(yt[i],pr[i]) for i in (rng.integers(0,len(yt),len(yt)) for _ in range(1000))]
print('bootstrap 95% CI',np.percentile(bs,[2.5,97.5]).round(3))
f=[]
for seed in range(5):
    a,b,c,d=train_test_split(X,y,test_size=0.2,stratify=y,random_state=seed)
    f.append(f1_score(d,(mk().fit(a,c).predict_proba(b)[:,1]>=0.57)))
print('5 random splits F1',np.round(f,3),'mean',round(np.mean(f),3),'sd',round(np.std(f),3))
yp=ytr.sample(frac=1,random_state=1).values
print('shuffled-label F1',round(f1_score(yt,mk().fit(Xtr,yp).predict(Xte)),3))
te=Xte.copy(); te['y']=yt; te['p']=pr
for g in ['Contract','Internet Type','Gender']:
    print(g,{k:round(f1_score(v.y,v.p),3) for k,v in te.groupby(g) if v.y.sum()>10})
print('tr F1',round(f1_score(ytr,(m.predict_proba(Xtr)[:,1]>=0.57)),3))
print('id overlap',len(set(df.loc[Xtr.index,'Customer ID'])&set(df.loc[Xte.index,'Customer ID'])))
