import pandas as pd, numpy as np
b='/home/claude/claude_side/stages/'
dem=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_demographics.xlsx')
loc=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_location.xlsx')
pop=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_population.xlsx')
srv=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_services.xlsx')
st=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_status.xlsx')
cg=(dem.merge(loc,on='Customer ID').merge(srv.drop(columns=['Count','Quarter']),on='Customer ID')
   .merge(st.drop(columns=['Count','Quarter']),on='Customer ID').merge(pop[['Zip Code','Population']],on='Zip Code',how='left'))
drop=['Count','Country','State','City','Lat Long','Zip Code','Under 30','Referred a Friend','Total Revenue','Dependents','Churn Label',
      'Customer Status','Churn Category','Churn Reason','Churn Score','Satisfaction Score','CLTV']
cg=cg.loc[:,~cg.columns.str.match(r'^Count(_[xy])?$')]; df=cg.drop(columns=[c for c in drop if c!='Count'])
print(df.shape); print('NaN:',df.isna().sum()[lambda s:s>0].to_dict())
y=df['Churn Value']
print('Offer NaN churn',y[df.Offer.isna()].mean(), df.groupby(df.Offer.fillna('None'))['Churn Value'].agg(['size','mean']).round(3).to_dict())
print('InternetType NaN == no internet:',(df['Internet Type'].isna()==(df['Internet Service']=='No')).all())
num=df.select_dtypes('number').columns.drop('Churn Value')
rows=[]
for c in num:
    s=df[c]; q1,q3=s.quantile([.25,.75]); i=q3-q1; lo,hi=q1-1.5*i,q3+1.5*i
    o=(s<lo)|(s>hi); z=((s-s.mean())/s.std()).abs()>3
    rows.append([c,s.min(),s.median(),s.max(),round(s.skew(),2),(s==0).sum(),o.sum(),round(lo,1),round(hi,1),z.sum(), round(y[o].mean(),3) if o.any() else None])
print(pd.DataFrame(rows,columns=['col','min','med','max','skew','zeros','iqr_out','lo','hi','z>3','churn_in_out']).to_string())
print('overall churn',y.mean().round(3))
# plausibility
print('TC vs tenure*MC ratio',(df['Total Charges']/(df['Tenure in Months']*df['Monthly Charge'])).describe().round(3).to_dict())
print('refund > total charges',(df['Total Refunds']>df['Total Charges']).sum())
print('GB>0 without internet',((df['Internet Service']=='No')&(df['Avg Monthly GB Download']>0)).sum())
print('LD>0 without phone',((df['Phone Service']=='No')&(df['Avg Monthly Long Distance Charges']>0)).sum())
print('extra data with unlimited',((df['Unlimited Data']=='Yes')&(df['Total Extra Data Charges']>0)).sum())
print('TLD vs avgLD*tenure ratio',(df['Total Long Distance Charges']/(df['Avg Monthly Long Distance Charges']*df['Tenure in Months'])).describe().round(3).to_dict())
print('dependents top',df['Number of Dependents'].value_counts().sort_index().to_dict())
print('referrals',df['Number of Referrals'].value_counts().sort_index().to_dict())
print('extra data',df['Total Extra Data Charges'].value_counts().sort_index().to_dict())
print('pop small',df.Population.nsmallest(5).tolist(), 'pop<100 customers',(df.Population<100).sum())
print('lat/long range',df.Latitude.agg(['min','max']).tolist(),df.Longitude.agg(['min','max']).tolist())
print('GB top',df['Avg Monthly GB Download'].value_counts().sort_index().tail(8).to_dict())
print('min monthly by svc',df.groupby(['Phone Service','Internet Service'])['Monthly Charge'].agg(['min','max','size']))
print('dup feature rows (excluding ID)',df.drop(columns=['Customer ID']).duplicated().sum())
print('cat levels',{c:df[c].nunique() for c in df.select_dtypes(exclude='number').columns if c!='Customer ID'})
