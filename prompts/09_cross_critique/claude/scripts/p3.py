import pandas as pd, numpy as np
m=pd.read_pickle('m.pkl'); y=m['Churn Value']
print('base rate', y.mean().round(4))
def rate(mask,name): print(f'{name}: n={mask.sum()} churn={y[mask].mean():.3f} vs rest {y[~mask].mean():.3f}')
rate(m.Contract_x!=m.Contract_y,'contract conflict')
rate(m.Dependents_x!=m.Dependents_y,'dependents conflict')
rate(m['Internet Type']=='Cable','cable')
rate((m.PaymentMethod=='Mailed check')&(m['Payment Method']=='Credit Card'),'mailed->CC')
rate(m.tenure==0,'tenure0')
print(m.loc[m.tenure==0,['Customer Status','Churn Value']].value_counts())
print(pd.crosstab(m['Customer Status'],y))
print(pd.crosstab(m['Customer Status'],m['Tenure in Months']<=3))
print(pd.crosstab(m['Satisfaction Score'],y))
print(m.groupby(y)['Churn Score'].describe())
print(m.groupby(y)['CLTV'].describe())
for c in ['Count','Count_lo','Count_se','Count_st','Quarter','Quarter_st','Country','State']:
    if c in m: print(c, m[c].unique()[:5])
print('senior vs age>=65 mismatch', ((m.Age>=65)!=(m['Senior Citizen']=='Yes')).sum())
print('under30 mismatch', ((m.Age<30)!=(m['Under 30']=='Yes')).sum())
rev=m['Total Charges']-m['Total Refunds']+m['Total Extra Data Charges']+m['Total Long Distance Charges']
print('revenue identity max err', (rev-m['Total Revenue']).abs().max())
ld=m['Avg Monthly Long Distance Charges']*m['Tenure in Months']
print('LD total vs avg*tenure corr', np.corrcoef(ld,m['Total Long Distance Charges'])[0,1])
print('referred vs n>0 mismatch', ((m['Number of Referrals']>0)!=(m['Referred a Friend']=='Yes')).sum())
print('city nunique', m.City.nunique())
for c in ['Offer','Referred a Friend','Unlimited Data','Streaming Music','Under 30']:
    print(pd.crosstab(m[c].fillna('None'),y,normalize='index').round(3).iloc[:,1].to_dict())
for c in ['Number of Referrals','Age','Avg Monthly GB Download','Total Refunds','Total Extra Data Charges','Number of Dependents']:
    print(c, m.groupby(y)[c].mean().round(2).to_dict())
print('Offer NaN', m.Offer.isna().sum(), 'InternetType NaN', m['Internet Type'].isna().sum())
print('churn category/reason NaN', m['Churn Category'].isna().sum(), m['Churn Reason'].isna().sum())
print('GB download when no internet', m.loc[m['Internet Service']=='No','Avg Monthly GB Download'].max())
print('total charges vs monthly*tenure xlsx corr', np.corrcoef(m['Monthly Charge']*m['Tenure in Months'],m['Total Charges'])[0,1])
