"""Check the measured branches using only procedural scenes and printed synthetic answers."""
from pathlib import Path
from collections import defaultdict
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flyonset_public import truth,build,endings,AUTH,FAMILIES,target,labels,measure,table
import flyvault_cases as gen

ROUTES=tuple(x+"_"+y for x in ("store","live")for y in ("pair","shift","plain"))
INTERVENE=("live_pair","store_shift","store_plain","sham")
FAR=tuple(n for n in gen.NEW if n.startswith("far"))
WIDTH=dict(transfer=3,six=6,single=1,double=2,merged=1,noise=1,mixed=96,reverse=96,longpause=96)
WIDTH.update({n:(12 if n.startswith("brief")else 96)for n in gen.NEW})


def worlds(t):
    earlier=truth([p[:2]for p in build(768,792,620821,123979,96)])
    a,b=endings()
    gold={k:earlier for k in ("mixed","reverse","longpause")}
    gold.update(transfer=truth(a[:128]),six=truth(b))
    for n in ("single","double","merged","noise"):
        txt="".join("abcdef"[j%6]if n in ("merged","double")else target(j//6,j%6)for j in range(180))
        gold[n]=[txt[k:k+12]for k in range(0,180,12)]
    assert len(t["events"])==96
    for n in (12,96):
        episodes=[v for v in t["events"]if v["n"]==n]
        assert len(episodes)==48
        pairs=[]
        for j,q in enumerate(episodes):
            read=lambda v:tuple(map(int,v[1:].split("_")))
            x,y=read(q["left"]),read(q["right"])
            assert q["j"]==j and x[:-4]==y[:-4]and len(x)==len(y)==n
            assert sorted(x[-4:])==sorted(y[-4:])
            assert sum(p!=z for p,z in zip(x,y))==2
            assert sum(c in gen.HOLD for c in x[-4:])==1
            assert sum(c>=15 for c in x[-4:])==2
            assert (x,y,tuple(map(int,q["dwell"][1:])),tuple(map(int,q["pause"][1:])))==gen.build(n)[j]
            pairs.append((x,y))
        g=truth(pairs)
        assert all(sum(x!=y for x,y in zip(z,z[6:]))==3 for z in g)
        for r in gen.RHYTHM:gold[("brief"if n==12 else "far")+r]=g
    return gold


def grade(t):
    gold=worlds(t)
    who=lambda q:(q["seed"],q["arm"],q["route"])
    trial=lambda q:(*who(q),q["panel"])
    base={}
    school={}
    lessons=defaultdict(list)
    for z in t["learning"]:
        lessons[who(z)].append(z)
        assert school.setdefault((z["seed"],z["step"]),z["shown"])==z["shown"]
        assert all(math.isfinite(float(z[k]))for k in ("align","norm","loss"))
    for z in t["fits"]:
        i,a,b=tag=who(z)
        assert i in (1,2,3)and a in FAMILIES and b in ROUTES and tag not in base
        assert z["n"]==(213 if a=="slots"else 219)and z["width"]==30
        assert all(re.fullmatch("[a-f0-9]{64}",z[v])for v in
                   ("scripts","first","last","course","fit","repeat","resume","weights","checkpoint"))
        v=lessons.pop(tag)
        assert [k["step"]for k in v]==list(range(1,513))and v[-1]["end"]==z["last"]
        assert math.isfinite(float(z["participant"]))and math.isfinite(float(z["start"]))
        base[tag]=z
    assert not lessons
    ans,steps=labels(t,trial)
    sets={}
    perfect={}
    archive={}
    pictures={}
    for q in t["panels"]:
        i,a,b,n=stamp=trial(q)
        k=n.split("_",1)[0]
        assert who(q)in base and stamp not in sets and k in gold
        assert n==k or (b=="store_pair"and k in FAR and n[len(k)+1:]in INTERVENE)
        assert pictures.setdefault(k,q["data"])==q["data"]
        choices=ans.pop(stamp)
        v=steps.pop(stamp)
        assert len(v)==WIDTH[k]+1
        result=measure(gold[k],choices,v)
        summary=dict(seed=i,arm=a,route=b,panel=n)
        good={j for j,r in enumerate(gold[k])if r==choices[j]}
        continuous=format(int(q["perfect"][1:],16),"0%db"%(len(choices)*12))
        assert len(continuous)==len(choices)*12 and re.fullmatch("[01]+",continuous)
        assert continuous.count("1")==result["never"]
        keep={j for j in range(len(choices))if continuous[j*12:j*12+12]=="1"*12}
        assert keep<=good
        sets[stamp]=good
        perfect[stamp]=keep
        archive[stamp]=q["trace"]
        hits=[z==g for z,g in zip("".join(choices),"".join(gold[k]))]
        active=sum(u and z for u,z in zip(hits,AUTH))if k in ("single","double","merged","noise")else -1
        t["scores"].append(dict(**summary,**result,active=active,continuous=len(keep),
                               first=next((j for j,r in enumerate(v)if r["first"]),-1),
                               recovered=sum(r["gain"]for r in v),lost=sum(r["drop"]for r in v)))
    assert not ans and not steps
    values={trial(q):q for q in t["scores"]}
    primary={}
    for tag in base:
        i,a,b=tag
        assert archive[tag+("single",)]==archive[tag+("merged",)]
        assert all(tag+(n,)in sets for n in WIDTH)
        def intersection(lookup,length,suffix=""):
            return set.intersection(*(lookup[tag+(length+r+suffix,)]for r in gen.RHYTHM))
        little=len(intersection(sets,"brief"))
        big=intersection(sets,"far")
        steady=intersection(perfect,"far")
        earlier=min(len(sets[tag+(k,)])for k in ("transfer","six"))
        fresh=len(set.intersection(*(sets[tag+(k,)]for k in ("mixed","reverse","longpause"))))
        small=min(values[tag+(k,)]["right"]for k in ("single","double"))
        noise=values[tag+("noise",)]["active"]
        met=int(earlier>=120 and little>=40 and len(big)>=40 and small==180 and noise==30 and len(steady)>=36)
        row=dict(seed=i,arm=a,route=b,base=earlier,history=fresh,short=little,long=len(big),steady=len(steady),
                 simple=small,noise=noise,passed=met)
        primary[tag]=row
        t["joint"].append(row)
        if b=="store_pair":
            for r in INTERVENE:
                other=intersection(sets,"far","_"+r)
                t["switch"].append(dict(seed=i,arm=a,route=r,before=len(big),after=len(other),
                                    repaired=len(other-big),spoiled=len(big-other)))
    for i in (1,2,3):
        for a in FAMILIES:
            if not all((i,a,b)in primary for b in ROUTES):continue
            z=primary[i,a,"store_pair"]
            lead=z["long"]-max(primary[i,a,r]["long"]for r in INTERVENE[:-1])
            ab={q["route"]:q for q in t["switch"]if (q["seed"],q["arm"])==(i,a)}
            diff=min(q["before"]-q["after"]for r,q in ab.items()if r!="sham")
            sham=ab["sham"]["spoiled"]
            t["decision"].append(dict(seed=i,arm=a,lead=lead,drop=diff,sham=sham,
                               task=z["passed"],attributed=int(lead>=8 and diff>=8 and sham<=1)))
        if all((i,a,"store_pair")in primary for a in FAMILIES):
            x,y=[primary[i,a,"store_pair"]for a in FAMILIES]
            t["family"].append(dict(seed=i,circuit=x["long"],gru=y["long"],gap=x["long"]-y["long"],
                                    specific=int(x["passed"]and x["long"]>=y["long"]+8)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","events","learning","groups","turns","panels"):t[k]=list(table("flyvault",k))
    grade(t)
    for k in ("scores","joint","switch","decision","family"):assert t[k]==list(table("flyvault",k)),k
    print("FLYVAULT",len(t["fits"]),t["family"])


if __name__=="__main__":check()
