#!/usr/bin/env python3
"""Create the aggregate-only public dashboard data from the original synthetic generator.

Run from the Spotify Listener Analytics repo:
    python dashboard_aggregates.py > dashboard_data.json

No row-level user IDs or personal attributes are exported. Requires the existing
requirements.txt. The user-level and daily synthetic cohorts are separate.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from demo_data import make_demo
from analysis_helpers import preprocess

PLANS = ["All","Free","Premium"]
DEVICES = ["All","Mobile","Desktop","Tablet"]
CITIES = ["All","Metro","Tier 2","Tier 3"]
VARIANTS = ["Control", "Test"]

def compare_minutes(data):
    control, test = [data[data.ab_test_variant.eq(v)].monthly_minutes for v in VARIANTS]
    means = [float(c.mean()) for c in (control,test)]
    sizes = [int(len(c)) for c in (control,test)]
    variances = [float(c.var(ddof=1)) for c in (control,test)]
    # Exact same Welch CI formula as the notebook; variance from each arm separately.
    delta = means[1] - means[0]
    terms = [v/n for v,n in zip(variances,sizes)]
    se = (sum(terms))**.5
    df = se**4 / sum(t*t/(n-1) for t,n in zip(terms,sizes))
    tcrit = float(stats.t.ppf(.975,df))
    p = float(stats.ttest_ind(test,control,equal_var=False).pvalue)
    return {"n": sizes, "means": means, "sd": [v**.5 for v in variances],
            "diff": delta, "lo": delta-tcrit*se, "hi": delta+tcrit*se, "p":p}

def compare_upgrades(data):
    # Do not call Premium-by-end a conversion among Premium starters.
    free = data[data.starting_subscription.eq("Free")]
    d = [free[free.ab_test_variant.eq(v)] for v in VARIANTS]
    counts = [int(len(f)) for f in d]
    if min(counts)==0:
        return None
    successes = [int(f.premium_converted.sum()) for f in d]
    rc,rt = [k/n for k,n in zip(successes,counts)]
    diff = (rt-rc)*100
    se = (rc*(1-rc)/counts[0] + rt*(1-rt)/counts[1])**.5 * 100
    return {"n":counts,"conversions":successes,"rates":[rc*100,rt*100],
            "diff":diff,"lo":diff-1.96*se,"hi":diff+1.96*se}

def build():
    u,d=make_demo()
    d=d.sort_values("date").reset_index(drop=True)
    assert len(u)==3200 and u.user_id.is_unique
    assert len(d)==120 and d.date.is_unique
    assert u.offline_downloads.isna().sum()==45
    assert set(u.starting_subscription)==set(PLANS[1:])
    assert set(u.device_type)==set(DEVICES[1:])
    assert set(u.city_tier)==set(CITIES[1:])
    assert u.premium_converted.isin([0,1]).all()
    assert u.loc[u.starting_subscription.eq("Premium"),"premium_converted"].eq(1).all()
    scopes={}
    for pi,plan in enumerate(PLANS):
        for di,dev in enumerate(DEVICES):
            for ci,city in enumerate(CITIES):
                subset=u
                for col,label in [("starting_subscription",plan),("device_type",dev),("city_tier",city)]:
                    if label!="All":
                        subset=subset[subset[col].eq(label)]
                assert subset.ab_test_variant.nunique()==2
                assert min(subset.ab_test_variant.value_counts())>1
                minutes=compare_minutes(subset)
                conv=compare_upgrades(subset)
                assert sum(minutes["n"])==len(subset)
                if conv:
                    assert all(k<=n for k,n in zip(conv["conversions"],conv["n"]))
                    assert sum(conv["n"])<=len(subset)
                scopes[f"{pi}:{di}:{ci}"]={"minutes":minutes,"conversion":conv}
    base=scopes["0:0:0"]
    assert round(base["minutes"]["diff"],1)==73.1
    assert [round(base["minutes"][k],1) for k in ["lo","hi"]]==[62.4,83.8]
    assert [round(v,2) for v in base["conversion"]["rates"]]==[13.82,19.31]
    assert round(base["conversion"]["diff"],2)==5.49
    # The notebook's regression uses raw features and fold-safe preprocessing.
    num=["weekly_sessions","playlists_created","playlists_followed","skip_rate",
         "offline_downloads","ad_interactions_per_week","age"]
    cat=["starting_subscription","ab_test_variant","city_tier","device_type","gender","podcast_listener"]
    Xtr,Xte,ytr,yte=train_test_split(u[num+cat],u.monthly_minutes,test_size=.2,random_state=42)
    model=make_pipeline(preprocess(num,cat,scale=True), LinearRegression()).fit(Xtr,ytr)
    pred=model.predict(Xte)
    baseline=np.full(len(yte),ytr.mean())
    def metrics(pred):
        return {"rmse":float(mean_squared_error(yte,pred)**.5),
                "mae":float(mean_absolute_error(yte,pred)),
                "r2":float(r2_score(yte,pred))}
    reg={"n_train":len(Xtr),"n_holdout":len(Xte),
         "linear":metrics(pred),"baseline":metrics(baseline)}
    assert round(reg["linear"]["rmse"],1)==96.9
    assert round(reg["baseline"]["rmse"],1)==163.1
    # Classifier accuracy trap: notebook's 5-fold outer CV, tuned KNN inner CV.
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
    from sklearn.metrics import make_scorer, precision_score
    free=u[u.starting_subscription.eq("Free")]
    fcat=[k for k in cat if k!="starting_subscription"]
    XF,yF=free[num+fcat],free.premium_converted
    outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=7)
    scoring={"accuracy":"accuracy","precision":make_scorer(precision_score,zero_division=0),
             "recall":"recall","f1":"f1","roc_auc":"roc_auc"}
    logistic=make_pipeline(preprocess(num,fcat,scale=True),
                           LogisticRegression(max_iter=2000,class_weight="balanced"))
    knn=GridSearchCV(make_pipeline(preprocess(num,fcat,scale=True),KNeighborsClassifier()),
                     {"kneighborsclassifier__n_neighbors":[5,15,31,51,81]},
                     cv=inner,scoring="roc_auc")
    def cv_metrics(m):
        r=cross_validate(m,XF,yF,cv=outer,scoring=scoring,error_score="raise")
        return {k:float(r[f"test_{k}"].mean()) for k in scoring}
    clf={"n":len(free),"positive_n":int(yF.sum()),"majority_accuracy":float(1-yF.mean()),
         "logistic":cv_metrics(logistic),"knn":cv_metrics(knn)}
    assert round(clf["logistic"]["roc_auc"],3)==.646
    assert round(clf["knn"]["accuracy"],3)==.833 and clf["knn"]["recall"]==0
    daily=[[date.strftime("%Y-%m-%d"),int(total),int(active),float(avg)]
           for date,total,active,avg in d[["date","total_minutes_streamed","active_users",
              "avg_minutes_per_active_user"]].itertuples(index=False,name=None)]
    assert all(active>0 and abs(total/active-avg)<1e-9 for _,total,active,avg in daily)
    return {"plans":PLANS,"devices":DEVICES,"cities":CITIES,"scopes":scopes,
            "regression":reg,"classification":clf,"daily":daily}

if __name__=="__main__":
    print(json.dumps(build(),separators=(",",":"),allow_nan=False))
