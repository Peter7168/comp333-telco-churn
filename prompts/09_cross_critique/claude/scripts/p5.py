import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
m=pd.read_pickle('m.pkl'); y=m['Churn Value'].values
csvcols=['gender','SeniorCitizen','Partner','Dependents_x','tenure','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract_x','PaperlessBilling','PaymentMethod','MonthlyCharges']
X=pd.get_dummies(m[csvcols].astype({'tenure':float,'MonthlyCharges':float}),dtype=float)
X['TotalCharges']=pd.to_numeric(m.TotalCharges,errors='coerce').fillna(0)
flags=pd.DataFrame({'c_contract':(m.Contract_x.str.lower()!=m.Contract_y.str.lower()),
 'c_dep':m.Dependents_x!=m.Dependents_y,'c_cable':(m['Internet Type']=='Cable')}).astype(float)
xl=m[['Contract_y','Dependents_y','Internet Type','Payment Method']].fillna('None')
xlx=['Age','Number of Dependents','Number of Referrals','Avg Monthly GB Download','Total Refunds','Total Extra Data Charges','Total Long Distance Charges','Avg Monthly Long Distance Charges','Population'] if 'Population' in m else ['Age','Number of Dependents','Number of Referrals','Avg Monthly GB Download','Total Refunds','Total Extra Data Charges','Total Long Distance Charges','Avg Monthly Long Distance Charges']
extra=pd.concat([m[xlx].astype(float),pd.get_dummies(m[['Offer','Referred a Friend','Unlimited Data','Streaming Music']].fillna('None'),dtype=float)],axis=1)
sets={'A CSV only':X,'CSV + XLSX versions of conflicting cols':pd.concat([X,pd.get_dummies(xl,dtype=float)],axis=1),
'CSV + 3 conflict flags':pd.concat([X,flags],axis=1),'CSV + XLSX-only extras':pd.concat([X,extra],axis=1),
'CSV + Satisfaction Score':pd.concat([X,m[['Satisfaction Score']].astype(float)],axis=1)}
cv=StratifiedKFold(5,shuffle=True,random_state=0)
for k,Z in sets.items():
    p=cross_val_predict(HistGradientBoostingClassifier(random_state=0),Z,y,cv=cv,method='predict_proba')[:,1]
    best=max(f1_score(y,p>=t) for t in np.arange(0.1,0.9,0.02))
    print(f'{k}: F1@0.5={f1_score(y,p>=0.5):.3f}  best-threshold F1={best:.3f}')
