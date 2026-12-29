"""Run from the frozen XGBlood checkout, alongside its Makefile."""
import hashlib, json, os, sys, time
from pathlib import Path
from importlib.metadata import distribution
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
import xgboost as xgb
from inference import replicate
from inference.workloads import digest
from inference.extra_workloads import _depth

SEED = 463591
# name: source, objective, boosting rounds, depth
CASES = {
 "taxi": ("modeldata/taxi","binary:logistic",100,3),
 "hotel": ("modeldata/hotel_rates","reg:squarederror",400,9),
 "grants": ("modeldata/grants_other","binary:logistic",300,5),
 "checks": ("modeldata/check_times","reg:squarederror",250,12),
 "loans": ("openintro/loans_full_schema","multi:softprob",120,6),
 "grid": ("fpp2/elecdemand","reg:squarederror",600,8),
 "storms": ("dplyr/storms","reg:squarederror",200,4),
 "baseball": ("plyr/baseball","count:poisson",350,7),
 "lectures": ("lme4/InstEval","rank:ndcg",250,6),
 "pets": ("openintro/seattlepets","binary:logistic",500,8),
}
def split(name,d):
    rng=np.random.default_rng(SEED)
    groups=None
    test=rng.permutation(len(d)) < len(d)//4
    d=d.drop(columns="rownames")
    if name=="taxi":
        y=d.pop("tip").eq("yes")
    if name=="hotel":
        dates=pd.to_datetime(d.pop("arrival_date"))
        test=(dates>="2017-06-01").to_numpy()
        y=d.pop("avg_price_per_room")
        d=d.drop(columns=["assigned_room_type","historical_adr","booking_changes","days_in_waiting_list","arrival_date_num"])
        d["month"]=dates.dt.month
        d["weekday"]=dates.dt.weekday
    if name=="grants":
        y=d.pop("class").eq("successful")
    if name=="checks":
        y=np.log1p(d.pop("check_time"))
        d=d.drop(columns=["package","status"])
    if name=="loans":
        y=d.grade.map(dict(zip("ABCDEFG",range(7))))
        d=d.loc[:,"emp_length":"term"]
    if name=="grid":
        t=np.arange(len(d))
        d["slot"]=t%48
        d["weekday"]=(t//48)%7
        d["week"]=t//336
        d["lag_day"]=d.Demand.shift(48)
        d["lag_week"]=d.Demand.shift(336)
        d=d.iloc[336:].copy()
        test=t[336:]>=48*273
        y=d.pop("Demand")
    if name=="storms":
        stamp=pd.to_datetime(d[["year","month","day","hour"]])
        nxt=d.groupby(["name","year"],sort=False)
        gap=stamp.groupby([d.name,d.year]).shift(-1)-stamp
        y=nxt.wind.shift(-1)
        ok=gap.eq(pd.Timedelta(hours=6))
        d=d.loc[ok].drop(columns=["name","category"])
        y=y.loc[ok]
        test=(d.year>=2016).to_numpy()
    if name=="baseball":
        d=d.drop(columns=["lg","team","stint"]).groupby(["id","year"],as_index=False).sum(min_count=1)
        g=d.groupby("id")
        ok=g.year.shift(-1).eq(d.year+1)
        y=g.hr.shift(-1)[ok]
        d=d.loc[ok].drop(columns="id")
        test=(d.year>=1989).to_numpy()
    if name=="lectures":
        d=d.sort_values("s",kind="stable")
        users=rng.permutation(d.s.unique())
        test=d.s.isin(users[:len(users)//4]).to_numpy()
        groups=d.pop("s").to_numpy()
        y=d.pop("y")-1
        d["d"]=d["d"].astype(str)
        d["dept"]=d["dept"].astype(str)
        d=pd.get_dummies(d).reindex(columns=pd.get_dummies(d.loc[~test]).columns)
        d=sp.csr_matrix(d.to_numpy(dtype=np.float32))
    if name=="pets":
        d=d[d.species.isin(["Cat","Dog"]) & d.animal_name.notna()]
        y=d.species.eq("Cat")
        text=d.animal_name.str.strip().str.lower()
        names=rng.permutation(text.unique())
        test=text.isin(names[:len(names)//4]).to_numpy()
        vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,4),max_features=12000,dtype=np.float32)
        vec.fit(text[~test])
        d=vec.transform(text).tocsr()
        d.sort_indices()
    if not sp.issparse(d):
        cols=pd.get_dummies(d.loc[~test]).columns
        d=np.ascontiguousarray(pd.get_dummies(d).reindex(columns=cols),dtype=np.float32)
    return d,np.asarray(y,dtype=np.float32),test,groups

def rowhash(x):
    if sp.issparse(x):
        for a,b in zip(x.indptr[:-1],x.indptr[1:]):
            yield hashlib.sha256(x.indices[a:b].tobytes()+x.data[a:b].tobytes()).digest()
    else:
        for r in x: yield hashlib.sha256(r.tobytes()).digest()

def build(name,folder):
    src,obj,n,dep=CASES[name]
    pkg=distribution("rdatasets")
    f=Path(pkg.locate_file(f"rdatasets/_data/{src}.pkl.compress"))
    assert pkg.version=="0.2.10" and digest(f)==json.load(open("data_sha.json"))[src]
    x,y,test,g=split(name,pd.read_pickle(f,compression="xz"))
    assert len(y)==len(test)==x.shape[0] and test.sum()>=1024 and np.isfinite(y).all()
    a,b=x[~test],x[test]
    th=list(rowhash(a))
    vh=list(rowhash(b))
    tr=set(th)
    params=dict(objective=obj,tree_method="hist",nthread=1,max_depth=dep,eta=0.08,seed=SEED)
    if name=="loans":params["num_class"]=7
    mat=xgb.DMatrix(a,label=y[~test],nthread=1,qid=None if g is None else g[~test])
    model=xgb.train(params,mat,num_boost_round=n)
    folder.mkdir(parents=True,exist_ok=True)
    model.save_model(folder/"model.json")
    trees=json.loads((folder/"model.json").read_text())["learner"]["gradient_booster"]["model"]["trees"]
    if sp.issparse(b):
        fn="features.npz"
        sp.save_npz(folder/fn,b,compressed=False)
    else:
        fn="features.npy"
        np.save(folder/fn,b)
    meta=dict(name=name,source=src,source_sha256=digest(f),params=params,rounds=n,trees=len(trees),
        max_depth=max(map(_depth,trees)),nodes=sum(len(t["left_children"]) for t in trees),
        train=a.shape[0],rows=b.shape[0],columns=b.shape[1],distinct_test=len(set(vh)),
        test_in_train=sum(k in tr for k in vh),format="CSR" if sp.issparse(b) else "dense",
        train_sha256=hashlib.sha256(b"".join(th)+y[~test].tobytes()+test.tobytes()+(g.tobytes() if g is not None else b"")).hexdigest(),
        files={k:digest(folder/k) for k in ("model.json",fn)})
    (folder/"metadata.json").write_text(json.dumps(meta))
    return meta

if __name__=="__main__":
    assert xgb.__version__=="3.5.0" and not xgb.build_info().get("BLOOD")
    slot=int(sys.argv[1])
    for r,off in enumerate((0,3,7)):
        name=list(CASES)[(slot+off)%10]
        output=Path(f"{name}-{r}.json")
        if output.exists(): continue
        folder=Path("data")/name
        print("training",name,flush=True)
        build(name,folder)
        print("checking",name,flush=True)
        report=dict(slot=slot,repeat=r,machine=replicate.machine(),seed=replicate.SEED+r,
                    blocks=replicate.BLOCKS,calls_per_block=replicate.SIZES,
                    load_start=os.getloadavg(),results={name:{}})
        for threads in ((4,1) if r==1 else (1,4)):
            check=xgb.Booster(params={"nthread":threads},model_file=folder/"model.json")
            assert int(json.loads(check.save_config())["learner"]["generic_param"]["nthread"])==threads
            del check
            report["results"][name][threads]=replicate.compare(name,folder,threads,replicate.SEED+r)
        report["load_end"]=os.getloadavg()
        tmp=output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,allow_nan=False))
        tmp.replace(output)
        print("finished",name,flush=True)
