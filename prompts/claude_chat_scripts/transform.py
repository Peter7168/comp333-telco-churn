import pandas as pd, numpy as np, runpy
ns=runpy.run_path('clean.py') if False else None
exec(open('clean.py').read().split("print(df.shape)")[0])
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer, OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
df=df.copy(); df[['Offer','Internet Type']]=df[['Offer','Internet Type']].fillna('None')
df['Number of Dependents']=df['Number of Dependents'].clip(upper=3)
df['has_refund']=(df['Total Refunds']>0).astype(int); df['has_extra_data']=(df['Total Extra Data Charges']>0).astype(int)
y=df.pop('Churn Value'); X=df.drop(columns=['Customer ID'])
binary=[c for c in X.select_dtypes(exclude='number') if X[c].nunique()==2]
nominal=['Offer','Internet Type','Payment Method']; ordinal=['Contract']
skew=['Total Charges','Total Long Distance Charges','Avg Monthly GB Download','Population','Total Refunds','Total Extra Data Charges']
plain=['Age','Tenure in Months','Monthly Charge','Avg Monthly Long Distance Charges','Number of Dependents','Number of Referrals','Latitude','Longitude']
flags=['has_refund','has_extra_data']
assert set(binary+nominal+ordinal+skew+plain+flags)==set(X.columns), set(X.columns)-set(binary+nominal+ordinal+skew+plain+flags)
print('binary',binary)
def pre(log=True,scale=True):
    sc=StandardScaler() if scale else 'passthrough'
    return ColumnTransformer([
      ('bin',OneHotEncoder(drop='if_binary'),binary),
      ('nom',OneHotEncoder(handle_unknown='ignore'),nominal),
      ('ord',OrdinalEncoder(categories=[['Month-to-Month','One Year','Two Year']]),ordinal),
      ('skew',make_pipeline(FunctionTransformer(np.log1p,feature_names_out='one-to-one') if log else 'passthrough',sc),skew),
      ('num',sc,plain),('flag','passthrough',flags)])
cv=StratifiedKFold(5,shuffle=True,random_state=0)
def s(p): return cross_val_score(p,X,y,cv=cv,scoring='f1').mean().round(3)
lr=lambda:LogisticRegression(max_iter=3000,class_weight='balanced')
print('LR log+scale',s(make_pipeline(pre(),lr())))
print('LR scale no log',s(make_pipeline(pre(log=False),lr())))
print('LR no scale no log',s(make_pipeline(pre(log=False,scale=False),lr())))
rf=lambda:RandomForestClassifier(400,class_weight='balanced',min_samples_leaf=3,random_state=0,n_jobs=-1)
print('RF raw',s(make_pipeline(pre(log=False,scale=False),rf())))
print('RF log+scale',s(make_pipeline(pre(),rf())))
p=pre().fit(X); print('n features out',p.transform(X).shape[1])
