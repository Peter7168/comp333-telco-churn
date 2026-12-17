import pandas as pd
b='/home/claude/claude_side/stages/'
dem=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_demographics.xlsx')
loc=pd.read_excel(b+'ibm_cognos/Telco_customer_churn_location.xlsx')
pro=pd.read_csv(b+'ibm_github/customer_profiles.csv')
m=pro.merge(dem,left_on='customerID',right_on='Customer ID')
print(pd.crosstab(m.Partner,m.Married))
g=loc.groupby('Zip Code')['Lat Long'].nunique(); print((g>1).sum()); z=g[g>1].index[0]; print(loc.loc[loc['Zip Code']==z,['Lat Long','Latitude','Longitude']].drop_duplicates())
print(loc['Zip Code'].value_counts().describe())
