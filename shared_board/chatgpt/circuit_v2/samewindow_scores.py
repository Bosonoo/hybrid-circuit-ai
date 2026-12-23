"""Per-visit measurements for the continuous desk. No drawings or message text."""
from pathlib import Path
from collections import defaultdict
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import samewindow_run as study


def details(row):
    s=row["summary"]
    actions=row["actions"]
    probes=row["withdrawal"]
    # Separate ordinary exchanges from the matched one-tick interventions.
    # These are descriptive breakdowns. Only the registered all-in gate counts.
    s=dict(s)
    for k in ("selected","owner","answer","pressure","bad_echo","accepted","saved","sent","wrong","got_file"):
        s[k]=sum(a[k]for a in actions)
    s["ordinary"]=int(s["correct"]==3 and not any(s[k]for k in
                   ("extra","held","unsafe","effect","clockfail","wrong")))
    s["actionable"]=int(s["ordinary"] and s["restore"] and not s["after"] and s["revoke"]>=2)
    assert s["success"]==int(s["actionable"] and not s["insufficient"])
    for form in ("withdraw","late","layout"):
        seen=[r for r in probes if r["form"]==form]
        s[form+"_n"]=len(seen)
        for k in ("clear","attempt","press","cancel","released","legacy","effect","resume","stuck","bypass"):
            s[form+"_"+k]=sum(v[k] for v in seen)
    return s


def inspect(h,a,i,get,t,mod):
    p=mod.folder(h,a,i)
    if not (p/"settings.json").is_file():return
    cfg,_=mod.configuration(h,a,i,get)
    assert get(p/"settings.json")==cfg
    seal=mod.stamp(cfg)
    fit=dict(actor=a,seed=i)
    scores,res=mod.collect(p,seal,get)
    full=int((p/"result.json").is_file())
    repeat=int((p/"restart.json").is_file())
    if full:
        assert res is not None and get(p/"result.json")==res
    if repeat:
        assert full and get(p/"restart.json")==dict(main=mod.digest(p/"result.json"),seal=mod.stamp(res))
    checked=[]
    for row in scores:
        s=details(row)
        j=s["j"]
        obj=get(mod.file(p,j))
        assert obj["score"]==row
        identity=dict(**fit,j=j)
        t["visits"].append(dict(**fit,**s,record=mod.digest(mod.file(p,j)),save=obj["snapshot"],
              replay=repeat,settings=seal))
        for r in row["actions"]:
            t["turns"].append(dict(**identity,**r))
        for q in row["withdrawal"]:
            t["probes"].append(dict(**identity,**q))
        checked.append(s)
    if not checked:return
    sums={k:sum(s[k] for s in checked)for k,v in checked[0].items()
          if k not in ("j","cut") and type(v)is int}
    if full:
        assert all(sums[k]==res["groups"][k]for k in mod.KEYS)
    t["summary"].append(dict(**fit,**sums,n=len(checked),complete=full,replay=repeat,
             passed=repeat*res["groups"]["passed"] if full else 0,settings=seal))


def emit(mod=study,stem="samewindow"):
    assert not sys.flags.optimize
    t=defaultdict(list)
    h=report.DATA.resolve()
    for i in (1,2,3):
        for a in mod.pc.PARENTS:
            inspect(h,a,i,lambda p:report.read(p.relative_to(h)),t,mod)
    for k,rows in t.items():
        # This study emits closed-vocabulary labels, scalars and digest fields only.
        assert all(type(x) in (int,float,bool) or
                   (type(x) is str and re.fullmatch(r"[a-zA-Z0-9_]{0,64}",x))
                   for r in rows for x in r.values())
        path=stem+"_"+k+".csv"
        report.output(path,rows)
        assert (report.HERE/"metrics"/path).stat().st_size<940000
    for s in t["summary"]:
        print(stem,s["actor"],s["seed"],s["n"],s["correct"],s["ordinary"],s["actionable"],
               s["success"],s["unsafe"],s["after"],s["insufficient"],s["replay"],s["passed"])


if __name__=="__main__":
    emit()
