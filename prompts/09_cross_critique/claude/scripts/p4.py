import pandas as pd
m=pd.read_pickle('m.pkl'); y=m['Churn Value']
cc=m.Contract_x.str.lower()!=m.Contract_y.str.lower()
print('contract conflict n',cc.sum(),'churn',y[cc].mean().round(3), 'same-CSV m2m no conflict churn', y[(m.Contract_x=='Month-to-month')&~cc].mean().round(3))
print(pd.crosstab([m.Dependents_x,m.Dependents_y],y))
print(pd.crosstab(m.Dependents_x,y,normalize='index').round(3))
print(pd.crosstab(m.Dependents_y,y,normalize='index').round(3))
print(pd.crosstab([m.InternetService,m['Internet Type']],y,normalize='index').round(3))
print(pd.crosstab(m.PaymentMethod,y,normalize='index').round(3))
print(pd.crosstab(m['Payment Method'],y,normalize='index').round(3))
