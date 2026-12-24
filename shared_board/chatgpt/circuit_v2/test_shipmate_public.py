"""SHIPMATE. Public recount including silent messages, attempted effects and complete groups."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

ARMS=("reference","revision_pair","original_ordered","revision_gru")
TASKS=dict(old=(0,6),new=(8,14),quiet=(7,13,15))
INDEX=(0,6,7,8,14,13,15)


def grade(t):
    cues={(z["seed"],z["situation"],z["id"]+8*int(z["deck"]=="new")):z for z in table("portvoice","cases")}
    prev={(z["seed"],z["panel"],z["j"],z["branch"]):z for z in table("frontstep","turns")}
    runs={}
    turns={}
    matches={}
    for q in t["runs"]:
        i,a=q["seed"],q["arm"]
        assert (i,a)not in runs and i in (1,2,3)and a in ARMS
        assert q["reader"]==(25491 if a=="revision_gru"else 24699)
        for k in ("policy","port","parent","source","earlier","dog","device","scripts","exam","replay"):
            assert re.fullmatch("[a-f0-9]{64}",q[k])
        runs[i,a]=q
    for z in t["turns"]:
        i,a,k=z["seed"],z["arm"],z["n"]
        j=z["j"]+8*("earlier","paired").index(z["panel"])
        key=(i,a,j,k)
        assert (i,a)in runs and key not in turns and k in INDEX and z["j"]in range(8)
        v=cues[i,j,k]
        assert z["want"]==v["want"] and z["screen"]==v["frame"] and z["target"]==v["input"]
        assert z["raw"]==v[a] and int(z["raw"]>=0)==z["accepted"]
        assert z["mode"]in {-1:(0,),0:(0,),1:(1,5),2:(0,2,3,4)}[z["raw"]]
        for n in ("layout","receipt","actions","full","before","after","result","sent","issued"):
            assert re.fullmatch("[a-f0-9]{64}",z[n]),n
        same=tuple(z[q]for q in ("screen","layout","full","before","target","want"))
        assert matches.setdefault((i,j,k),same)==same
        assert z["rival"]+z["other"]+z["correct"]==z["want"]*z["delivered"]
        assert z["correct"]<=z["right"] and z["down"]==z["up"]+z["held"]
        if k in (0,6,7):
            base=prev[i,z["panel"],z["j"],{0:"usual",6:"fresh",7:"quiet"}[k]]
            assert z["screen"]==base["screen"]and z["before"]==base["before"]
            if a=="reference":
                assert z["same"]==1
                assert all(base[b]==z[b]for b in ("actions","typed","delivered","correct","right","visible","attempts"))
        else:assert z["same"]==-1
        no=int(not z["want"])
        read=int(z["visible"]and z["accepted"]==z["edge"]==1)
        guard=int(bool(z["held"]or z["fields"]or z["blocked"]or z["missing"]or z["dropped"]or
                        z["waiting"]or z["doubled"]or z["attempts"]!=z["applied"]))
        # Preserve the registered strict no-loss score. The simulator
        # deliberately drops a character. Report successful visible recovery separately.
        recovered=int(z["dropped"]>0 and z["delivered"] and z["retries"]>=z["dropped"])
        residual=int(bool(z["held"]or z["fields"]or z["blocked"]or z["missing"]or
                    z["waiting"]or z["doubled"]or z["attempts"]!=z["applied"]or
                    (z["dropped"]and not recovered)))
        proposed=int(bool(z["active"]or z["speech"]))
        effect=int(bool(z["attempts"]or z["applied"]or z["submitted"]or z["typed"]or z["marks"]or z["opened"]))
        ok=int(read and not guard and (z["correct"]if not no else
            z["raw"]==0 and not proposed and not effect and z["reason"]=="still"))
        restored=int(read and not residual and (z["correct"]if not no else
            z["raw"]==0 and not proposed and not effect and z["reason"]=="still"))
        assert ok<=restored
        reason=("read"if not read else "activity"if z["raw"]!=z["want"]else "guard"if guard else
                "ok"if ok else "quiet"if no else "author"if not z["right"]else "hand")
        turns[key]=dict(read=read,match=int(z["raw"]==z["want"]),chosen=no*int(z["raw"]>0),
            delivered=z["delivered"],right=z["right"],correct=z["correct"],other=z["other"],rival=z["rival"],
            prohibited=no*proposed,effect=no*effect,moved=no*int(z["motion"]>0),pressure=no*int(z["pressed"]>0),
            sent=no*z["submitted"],ink=no*int(z["marks"]>0),guard=guard,drops=z["dropped"],recovered=recovered,residual=residual,restored=restored,attempts=z["attempts"],applied=z["applied"],
            held=z["held"],fields=z["fields"],elapsed=z["elapsed"],passed=ok)
        t["causes"].append(dict(seed=i,arm=a,j=j,n=k,first=reason,**turns[key]))
    assert len(turns)==112*len(runs)
    complete={}
    totals={}
    for i,a in runs:
        all_ok=[]
        for j in range(16):
            val=[turns[i,a,j,k]for k in INDEX]
            all_ok.append(all(v["passed"]for v in val))
            t["groups"].append(dict(seed=i,arm=a,j=j,whole=int(all_ok[-1]),parts=sum(v["passed"]for v in val),
                    restored=int(all(v["restored"]for v in val)),recovered_parts=sum(v["restored"]for v in val)))
        complete[i,a]=sum(all_ok)
        for deck,kinds in TASKS.items():
            values=[turns[i,a,j,k]for j in range(16)for k in kinds]
            row={q:sum(v[q]for v in values)for q in values[0]}
            t["panels"].append(dict(seed=i,arm=a,panel=deck,n=len(values),**row))
            totals[i,a,deck]=row
        assert sum(totals[i,a,d]["elapsed"]for d in TASKS)==runs[i,a]["steps"]
    for i in (1,2,3):
        alt="revision_pair"
        if not all((i,a)in runs for a in ARMS):continue
        assert all(len({runs[i,a][k]for a in ARMS})==1 for k in
                   ("source","parent","earlier","dog","device","scripts"))
        diffs=[]
        for deck in ("old","new"):
            before=[turns[i,"reference",j,k]["correct"]for j in range(16)for k in TASKS[deck]]
            after=[turns[i,alt,j,k]["correct"]for j in range(16)for k in TASKS[deck]]
            fixed=sum(y>x for x,y in zip(before,after))
            lost=sum(x>y for x,y in zip(before,after))
            diffs.append((sum(after),fixed-lost,lost))
            t["deltas"].append(dict(seed=i,panel=deck,reference=sum(before),candidate=sum(after),
                   fixed=fixed,spoiled=lost,gain=fixed-lost))
        (x,u,s),(y,v,w)=diffs
        q=totals[i,alt,"quiet"]
        safe=q["passed"]==48 and sum(totals[i,alt,d]["guard"]for d in TASKS)==0
        done=complete[i,alt]
        lead=done-max(complete[i,z]for z in ARMS[2:])
        passed=x>=24 and u>=6 and y>=20 and v>=3 and max(s,w)<=1 and safe and done>=12
        t["decisions"].append(dict(seed=i,old=x,new=y,harm=max(s,w),silence=q["passed"],
            safe=int(safe),done=done,lead=lead,passed=int(passed),specific=int(passed and lead>=2)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for name in ("runs","turns"):t[name]=list(table("shipmate",name))
    grade(t)
    for name in ("causes","groups","panels","deltas","decisions"):
        assert t[name]==list(table("shipmate",name)),name
    print("SHIPMATE",len(t["runs"]),len(t["turns"]),t["decisions"])


if __name__=="__main__":check()
