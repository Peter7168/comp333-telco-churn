import warnings; warnings.filterwarnings('ignore')
exec(open('transform.py').read().split("cv=StratifiedKFold")[0])
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
cv=StratifiedKFold(5,shuffle=True,random_state=0)
yv=y.values
# 1. leakage: each candidate column alone, depth-3 tree
st2=cg.set_index('Customer ID').loc[df['Customer ID']]
cand={c:st2[c] for c in ['Satisfaction Score','Churn Score','CLTV','Customer Status','Churn Category','Churn Reason','Churn Label','Total Revenue']}
cand.update({c:X[c] for c in ['Contract','Tenure in Months','Offer','Number of Referrals','Monthly Charge','Internet Type','Age']})
print('--- single-feature depth-3 tree, CV F1 / AUC')
for c,s in cand.items():
    v=s.reset_index(drop=True)
    v=pd.factorize(v.astype(str).fillna('NA'))[0].reshape(-1,1) if v.dtype==object or str(v.dtype)=='str' else v.fillna(-1).values.reshape(-1,1)
    p=cross_val_predict(DecisionTreeClassifier(max_depth=3,class_weight='balanced',random_state=0),v,yv,cv=cv,method='predict_proba')[:,1]
    print(f'{c:30s} F1={f1_score(yv,p>=.5):.3f} AUC={roc_auc_score(yv,p):.3f}')
# 2. redundancy: correlations among numerics
num=X.select_dtypes('number')
cor=num.corr().abs(); pairs=[(a,b,round(cor.loc[a,b],3)) for i,a in enumerate(cor) for b in cor.columns[i+1:] if cor.loc[a,b]>0.7]
print('--- |r|>0.7',pairs)
print('TotalCharges vs tenure*monthly r',np.corrcoef(X['Total Charges'],X['Tenure in Months']*X['Monthly Charge'])[0,1].round(3))
# 3. importance
P=pre().fit(X); Xt=P.transform(X); names=P.get_feature_names_out()
mi=pd.Series(mutual_info_classif(Xt,yv,random_state=0),index=names).sort_values(ascending=False)
print('--- MI top/bottom'); print(mi.round(4).head(15).to_string()); print(mi.round(4).tail(12).to_string())
from sklearn.model_selection import train_test_split
Xtr,Xte,ytr,yte=train_test_split(X,y,stratify=y,test_size=.25,random_state=0)
rf=lambda:RandomForestClassifier(400,class_weight='balanced',min_samples_leaf=3,random_state=0,n_jobs=-1)
lr=lambda:LogisticRegression(max_iter=3000,class_weight='balanced')
rfp=make_pipeline(pre(log=False,scale=False),rf()).fit(Xtr,ytr)
pi=permutation_importance(rfp,Xte,yte,scoring='f1',n_repeats=10,random_state=0,n_jobs=-1)
pis=pd.Series(pi.importances_mean,index=X.columns).sort_values(ascending=False)
print('--- RF permutation importance (F1 drop, raw columns)'); print(pis.round(4).to_string())
lrp=make_pipeline(pre(),LogisticRegression(penalty='l1',C=0.05,solver='liblinear',class_weight='balanced')).fit(X,y)
coef=pd.Series(lrp[-1].coef_[0],index=names); print('--- L1 zeroed',list(coef[coef==0].index))
pis.to_csv('perm_imp.csv')
# 4. ablations / new features (5-fold CV F1)
def score(Xd, cols_def=None):
    b=[c for c in binary if c in Xd]; n=[c for c in nominal if c in Xd]; o=[c for c in ordinal if c in Xd]
    sk=[c for c in skew if c in Xd]; pl=[c for c in Xd if c not in b+n+o+sk and Xd[c].dtype.kind in 'if']
    def P(log,scale):
        sc=StandardScaler() if scale else 'passthrough'
        return ColumnTransformer([('b',OneHotEncoder(drop='if_binary'),b),('n',OneHotEncoder(handle_unknown='ignore'),n),
          ('o',OrdinalEncoder(categories=[['Month-to-Month','One Year','Two Year']]),o),
          ('s',make_pipeline(FunctionTransformer(np.log1p) if log else 'passthrough',sc),sk),('p',sc,pl)])
    r=[cross_val_score(make_pipeline(P(1,1),lr()),Xd,y,cv=cv,scoring='f1').mean(),
       cross_val_score(make_pipeline(P(0,0),rf()),Xd,y,cv=cv,scoring='f1').mean()]
    return np.round(r,3)
print('--- ablations [LR, RF]')
print('all 34', score(X))
low=['Gender','Phone Service','Multiple Lines','Device Protection Plan','Streaming Movies','Streaming TV','Streaming Music','Online Backup','Avg Monthly Long Distance Charges']
print('drop weak',low, score(X.drop(columns=low)))
print('drop lat/long/pop', score(X.drop(columns=['Latitude','Longitude','Population'])))
print('drop Total Charges', score(X.drop(columns=['Total Charges'])))
X2=X.copy()
X2['n_addons']=(X[['Online Security','Online Backup','Device Protection Plan','Premium Tech Support','Streaming TV','Streaming Movies','Streaming Music','Unlimited Data']]=='Yes').sum(1)
X2['n_protect']=(X[['Online Security','Online Backup','Device Protection Plan','Premium Tech Support']]=='Yes').sum(1)
X2['charge_ratio']=X['Total Charges']/(X['Tenure in Months']*X['Monthly Charge'])
X2['new_customer']=(X['Tenure in Months']<=6).astype(int)
X2['m2m_fiber']=((X.Contract=='Month-to-Month')&(X['Internet Type']=='Fiber Optic')).astype(int)
X2['has_referral']=(X['Number of Referrals']>0).astype(int)
print('+ engineered', score(X2))
for c in ['n_addons','n_protect','charge_ratio','new_customer','m2m_fiber','has_referral']:
    print('  churn by', c, X2.groupby(pd.qcut(X2[c],4,duplicates='drop') if X2[c].nunique()>10 else X2[c])['Churn Value' if False else c].size().to_dict() if False else y.groupby(pd.qcut(X2[c],4,duplicates='drop') if X2[c].nunique()>10 else X2[c]).mean().round(3).to_dict())
print('+ engineered - weak', score(X2.drop(columns=low)))
