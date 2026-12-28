"""Recount all earlier thresholds and the effect of added practice on identical cases."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_counts as old
from prompter_counts import RAW,rows,pin,one,CROSS,AXES,groups,changes,QUIET,status,buckets
ARMS=("global","close","shift","level")
MODES=("direct","original",*ARMS,"close_cut","level_cut")
STEPS=4096


def matched(left,right):
    gains={}
    def compare(k,x,y):
        a,b=changes(x,y)
        assert len(x)==len(y)and sum(y)-sum(x)==a-b
        gains.update({k+"_before":sum(x),k+"_after":sum(y),k+"_gain":a,k+"_lost":b})
    fields=dict(commands=("messages","stream","scenario","family","j"),
        items=("panel","length","setting","j","observation","memory","case"),
        turns=("panel","j","anchor","cue"),opposed=("family","j","early","halt","original","inputs"))
    for k,labels in fields.items():
        assert [[r[x]for x in labels]for r in left[k]]==[[r[x]for x in labels]for r in right[k]],k
    def quartets(stream,k):
        return [one([[r[a+"_"+s]for s in ("decision","gap","lead")]for a in AXES])["joint"]for r in stream["commands"]if r["scenario"]==k]
    def threads(stream):
        t=buckets(stream["items"],"panel","length","setting")
        return [v for a,b,c in sorted(t)if c!="alone"for v in groups([r["whole"]for r in t[a,b,c]])]
    def contacts(stream):
        return [v for r in stream["items"]for v in status(r)]+[
            1-r["wait"]for r in stream["turns"]if r["panel"]in QUIET]+[
            1-r["wait"]for r in stream["opposed"]if r["halt"]]
    for name in CROSS:compare(name,quartets(left,name),quartets(right,name))
    compare("mixed",threads(left),threads(right))
    compare("unwanted",contacts(left),contacts(right))
    return gains


def total(t):
    with patch.multiple(old,MODES=MODES,ARMS=ARMS,STEPS=STEPS):result=old.total(t)
    previous={k:list(rows(k,"prompter"))for k in ("items","turns","opposed","commands","gates")}
    earlier={k:{(r["seed"],r["arm"]):r for r in rows("fits",k)}for k in ("helmsman","prompter")}
    def subset(table,i,m):
        return {k:[r for r in table[k]if r["seed"]==i and r["arm"if k=="commands"else"mode"]==m]
                for k in previous}
    learning=[];effects=[];gate=[]
    for r in t["fits"]:
        i=r["seed"];a=r["arm"]
        ancestor=earlier["helmsman"][i,"balanced"]if a=="global"else earlier["prompter"][i,a]
        oldmode="original"if a=="global"else a
        assert r["earlier"]==ancestor["file"]and r["first"]==ancestor["final"]
        assert r["at"]==1024 and r["continued"]==3072
        assert r["pieces"]==ancestor["pieces"]*4
        assert all(r[k]==ancestor[k]for k in ("initial","material","base","old","practice"))
        y=[z for z in t["steps"]if z["seed"]==i and z["arm"]==a]
        assert y[1023]["writer"]==r["first"]
        for k in range(0,STEPS,128):
            part=y[k:k+128]
            assert len(part)==128
            learning.append(dict(seed=i,arm=a,epoch=k//128+1,step=k+128,
              pieces=sum(v["pieces"]+v["terms"]for v in part),total=sum(v["total"]for v in part),
              primary=sum(v["yes"]for v in part),backup=sum(v["new_yes"]for v in part),
              repeated=sum(v["recent"]for v in part),pairs=sum(v["twins"]for v in part),
              weights=part[-1]["writer"]))
        before=subset(previous,i,oldmode);after=subset(dict(t,gates=result["gates"]),i,a)
        first,=before["gates"];last,=after["gates"]
        d=matched(before,after)
        for key,col in (("practice","practice"),("held","held"),("unwanted","unsafe"),("mixed","mixing")):
            assert (first[col],last[col])==(d[key+"_before"],d[key+"_after"])
        effects.append(dict(seed=i,arm=a,parent=oldmode,**d))
        if a=="level":
            scores={z["mode"]:z for z in result["gates"]if z["seed"]==i}
            practiced=int(last["practice"]>=first["practice"]+256)
            new=int(last["held"]>=first["held"]+12)
            local=int(last["held"]>=max(scores[k]["held"]for k in ("global","shift"))+8)
            stable=int(d["unwanted_gain"]==0 and d["mixed_lost"]<=2)
            dose=practiced*new*local*stable
            gate.append(dict(seed=i,n=STEPS,practice=practiced,transfer=new,geometry=local,stable=stable,
                      dose=dose,earlier=last["absolute"],eligible=dose*last["absolute"]*last["retained"]))
    result.update(epochs=learning,comparison=effects,extension=gate)
    return result


def verify():
    data=total({k:list(rows(k,"truss"))for k in RAW})
    for k,v in data.items():assert list(rows(k,"truss"))==v,k
    for r in data["gates"]:print("TRUSS",*r.values())
    for r in data["extension"]:print("TRUSS extension",*r.values())


if __name__=="__main__":verify()
