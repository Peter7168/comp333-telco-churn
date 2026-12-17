import pandas as pd, numpy as np
b='/home/claude/claude_side/stages/'
dem=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_demographics.xlsx')
loc=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_location.xlsx')
pop=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_population.xlsx')
srv=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_services.xlsx')
st=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_status.xlsx')
bil=pd.read_csv(b+'ibm_github/account_billing.csv')
pro=pd.read_csv(b+'ibm_github/customer_profiles.csv')
sub=pd.read_csv(b+'ibm_github/service_subscriptions.csv')
gh=pro.merge(bil,on='customerID',validate='1:1').merge(sub,on='customerID',validate='1:1').rename(columns={'customerID':'Customer ID'})
cg=dem.merge(loc,on='Customer ID',validate='1:1').merge(srv,on='Customer ID',validate='1:1',suffixes=('','_s')).merge(st,on='Customer ID',validate='1:1',suffixes=('','_st'))
cg=cg.merge(pop[['Zip Code','Population']],on='Zip Code',how='left',validate='m:1')
m=cg.merge(gh,on='Customer ID',how='outer',validate='1:1',indicator=True)
print(m._merge.value_counts().to_dict(), m.shape)
y=m['Churn Value']
d=m[m.Contract!=m['Contract_y'] if 'Contract_y' in m else None] if False else None
ct=m['Contract_x'].str.lower(); cg_ct=ct
gh_ct=m['Contract_y'].str.lower()
dis=cg_ct!=gh_ct
print('contract disagree',dis.sum(),'churn rate',y[dis].mean(), 'by cognos',m[dis].groupby('Contract_x')['Churn Value'].agg(['size','mean']).to_dict(), 'by gh', m[dis].groupby('Contract_y')['Churn Value'].agg(['size','mean']).to_dict())
print('churn by contract cognos',m.groupby('Contract_x')['Churn Value'].mean().round(3).to_dict(),' gh',m.groupby('Contract_y')['Churn Value'].mean().round(3).to_dict())
print('churn by pay cognos',m.groupby('Payment Method')['Churn Value'].mean().round(3).to_dict(),' gh',m.groupby('PaymentMethod')['Churn Value'].mean().round(3).to_dict())
dd=m.Dependents_x!=m.Dependents_y
print('dep disagree',dd.sum(), m[dd].groupby(['Dependents_x','Dependents_y'])['Churn Value'].agg(['size','mean']))
print('churn by dep cognos',m.groupby('Dependents_x')['Churn Value'].mean().round(3).to_dict(),'gh',m.groupby('Dependents_y')['Churn Value'].mean().round(3).to_dict())
print('internet type x gh',m.groupby(['InternetService','Internet Type'],dropna=False)['Churn Value'].agg(['size','mean']))
t=m['Tenure in Months']!=m.tenure
print(m.loc[t,['tenure','Tenure in Months','Customer Status','Monthly Charge','Total Charges','TotalCharges']].head(3))
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
leak=['Satisfaction Score','Customer Status','Churn Label','Churn Value','Churn Score','CLTV','Churn Category','Churn Reason']
drop=['Customer ID','Count','Count_s','Count_st','Quarter','Quarter_st','Country','State','City','Lat Long','Zip Code','Under 30','Referred a Friend','Total Revenue','Dependents_x','_merge']
ghcols=list(gh.columns.drop('Customer ID'))
ghcols=[c if c in m else c+'_y' for c in ghcols]
base=[c for c in cg.columns if c not in leak+drop and c not in ('Dependents',)]
base=[c if c in m else c+'_x' for c in base]
def f1(cols):
    X=pd.get_dummies(m[cols].fillna('None'),drop_first=True).astype(float)
    p=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced'))
    return cross_val_score(p,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),scoring='f1').mean().round(3)
m['flag_contract']=dis.astype(int); m['flag_dep']=dd.astype(int)
print('cognos only',f1(base))
gh_feats=[c for c in ghcols if c not in ('Churn','TotalCharges')]
print('github only',f1(gh_feats))
print('cognos + gh PaymentMethod',f1(base+['PaymentMethod']))
print('cognos + disagreement flags (DO NOT USE)',f1(base+['flag_contract','flag_dep']))
