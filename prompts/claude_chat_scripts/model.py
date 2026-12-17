import warnings, time; warnings.filterwarnings('ignore')
exec(open('transform.py').read().split("cv=StratifiedKFold")[0])
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split, TunedThresholdClassifierCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
X=X.copy()
X['m2m_fiber']=((X.Contract=='Month-to-Month')&(X['Internet Type']=='Fiber Optic')).astype(int)
X['new_customer']=(X['Tenure in Months']<=6).astype(int)
X['n_protect']=(X[['Online Security','Online Backup','Device Protection Plan','Premium Tech Support']]=='Yes').sum(1)
X['n_addons']=(X[['Online Security','Online Backup','Device Protection Plan','Premium Tech Support','Streaming TV','Streaming Movies','Streaming Music','Unlimited Data']]=='Yes').sum(1)
X['has_referral']=(X['Number of Referrals']>0).astype(int)
plain+= ['m2m_fiber','new_customer','n_protect','n_addons','has_referral']
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=0)
models={
 'Dummy (always churn)':(pre(),DummyClassifier(strategy='constant',constant=1)),
 'LogReg':(pre(),LogisticRegression(max_iter=3000,class_weight='balanced')),
 'DecisionTree':(pre(0,0),DecisionTreeClassifier(max_depth=6,min_samples_leaf=20,class_weight='balanced',random_state=0)),
 'KNN(k=25)':(pre(),KNeighborsClassifier(25)),
 'SVM-RBF':(pre(),SVC(class_weight='balanced',probability=False,random_state=0)),
 'RandomForest':(pre(0,0),RandomForestClassifier(500,min_samples_leaf=3,class_weight='balanced',random_state=0,n_jobs=-1)),
 'HistGB':(pre(0,0),HistGradientBoostingClassifier(learning_rate=0.05,max_iter=300,max_leaf_nodes=15,class_weight='balanced',random_state=0)),
}
res={}
for n,(p,m) in models.items():
    t=time.time()
    r=cross_validate(make_pipeline(p,m),Xtr,ytr,cv=cv,scoring=['f1','precision','recall','roc_auc'])
    res[n]=dict(F1=r['test_f1'].mean(),F1_sd=r['test_f1'].std(),P=r['test_precision'].mean(),R=r['test_recall'].mean(),AUC=r['test_roc_auc'].mean(),sec=time.time()-t)
print(pd.DataFrame(res).T.round(3).sort_values('F1',ascending=False).to_string())
# threshold tuning (inner CV) for top models
for n in ['LogReg','RandomForest','HistGB']:
    p,m=models[n]
    tt=TunedThresholdClassifierCV(make_pipeline(p,m),scoring='f1',cv=5,random_state=0)
    r=cross_validate(tt,Xtr,ytr,cv=cv,scoring=['f1','precision','recall'])
    print(f'{n} +tuned threshold: F1={r["test_f1"].mean():.3f}±{r["test_f1"].std():.3f} P={r["test_precision"].mean():.3f} R={r["test_recall"].mean():.3f}')
# small grid for HistGB
g=GridSearchCV(make_pipeline(pre(0,0),HistGradientBoostingClassifier(class_weight='balanced',random_state=0)),
  {'histgradientboostingclassifier__learning_rate':[0.03,0.1],'histgradientboostingclassifier__max_leaf_nodes':[7,15,31],
   'histgradientboostingclassifier__max_iter':[200,400],'histgradientboostingclassifier__l2_regularization':[0,1]},scoring='f1',cv=cv,n_jobs=-1).fit(Xtr,ytr)
print('HGB grid best',round(g.best_score_,3),g.best_params_)
# final hold-out once
for n,est in [('HistGB tuned+thr',TunedThresholdClassifierCV(g.best_estimator_,scoring='f1',cv=5,random_state=0)),
              ('LogReg+thr',TunedThresholdClassifierCV(make_pipeline(pre(),LogisticRegression(max_iter=3000,class_weight='balanced')),scoring='f1',cv=5,random_state=0)),
              ('RF+thr',TunedThresholdClassifierCV(make_pipeline(*models['RandomForest']),scoring='f1',cv=5,random_state=0))]:
    est.fit(Xtr,ytr); pr=est.predict(Xte); s=est.predict_proba(Xte)[:,1]
    print(f'HOLDOUT {n}: F1={f1_score(yte,pr):.3f} P={precision_score(yte,pr):.3f} R={recall_score(yte,pr):.3f} AUC={roc_auc_score(yte,s):.3f} PR-AUC={average_precision_score(yte,s):.3f} thr={est.best_threshold_:.2f}')
