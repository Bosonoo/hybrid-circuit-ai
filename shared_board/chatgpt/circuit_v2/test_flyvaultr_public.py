"""Public independent chronology and completion checks, including all spoiled groups."""
import sys,re,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvaultr_cases as extra
from test_flyvault_public import worlds,truth,gen,AUTH,table,labels,measure,FAMILIES,WIDTH as previous
WIDTH={**previous,**{k:96 for k in extra.NEW}}


def grade(t):
    gold=worlds({"events":list(table("flyvault","events"))})
    o={s[-4:] for n in (12,96)for u in gen.build(n)for s in u[:2]}
    f=extra.fresh()
    assert len(f)==48 and len({z[-4:]for p in f for z in p[:2]}-o)==96
    goal=truth([z[:2]for z in f])
    assert all(sum(x!=y for x,y in zip(z,z[6:]))==3 for z in goal)
    gold.update({k:goal for k in extra.NEW})
    who=lambda q:(q["seed"],q["arm"],q["route"])
    trial=lambda q:(*who(q),q["panel"])
    base={}
    school={}
    lessons=defaultdict(list)
    for z in t["learning"]:
        lessons[who(z)].append(z)
        assert school.setdefault((z["seed"],z["step"],z["route"]),z["shown"])==z["shown"]
        assert school.setdefault((z["seed"],z["step"],"labels"),z["data"])==z["data"]
        assert all(math.isfinite(float(z[k]))for k in ("align","norm","loss"))
    inherited={who(v)[:2]:v for v in table("flyvault","fits") if v["route"]=="store_pair"}
    for z in t["fits"]:
        i,a,b=tag=who(z)
        assert i in (1,2,3)and a in FAMILIES and b in extra.MODES and tag not in base
        assert z["n"]==(213 if a=="slots"else 219)and z["width"]==30
        orig=inherited[i,a]
        assert all(z[k]==orig[k]for k in ("first","course"))
        assert z["source"]==orig["repeat"]
        assert all(re.fullmatch("[a-f0-9]{64}",z[v])for v in
                   ("scripts","first","last","course","fit","repeat","resume","weights","checkpoint"))
        if b=="parent":
            assert z["last"]==orig["last"]
        else:
            v=lessons.pop(tag)
            assert [k["step"]for k in v]==list(range(1,513))and v[-1]["end"]==z["last"]
        base[tag]=z
    assert not lessons
    passages=defaultdict(list)
    for v in t["groups"]:
        assert re.fullmatch("u[01]{12}",v["perfect"])
        passages[trial(v)].append(v["perfect"][1:])
    combined={}
    ans,steps=labels(t,trial)
    sets={}
    perfect={}
    archive={}
    pictures={}
    for q in t["panels"]:
        i,a,b,n=stamp=trial(q)
        k=n
        assert who(q)in base and stamp not in sets and k in gold
        assert pictures.setdefault(k,q["data"])==q["data"]
        choices=ans.pop(stamp)
        v=steps.pop(stamp)
        assert len(v)==WIDTH[k]+1
        result=measure(gold[k],choices,v)
        summary=dict(seed=i,arm=a,route=b,panel=n)
        good={j for j,r in enumerate(gold[k])if r==choices[j]}
        continuous="".join(passages.pop(stamp))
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
        complete=set.intersection(*(sets[tag+(k,)]for k in extra.NEW))
        clean=set.intersection(*(perfect[tag+(k,)]for k in extra.NEW))
        combined[tag]=complete
        row=dict(seed=i,arm=a,route=b,base=earlier,history=fresh,short=little,long=len(big),steady=len(steady),
                 simple=small,noise=noise,earlier=met,confirm=len(complete),clean=len(clean),
                 passed=int(met and little>=46 and len(complete)>=40 and len(clean)>=36))
        primary[tag]=row
        t["joint"].append(row)
    assert not passages
    for i in (1,2,3):
        for a in FAMILIES:
            if any((i,a,k)not in base for k in extra.MODES):continue
            early=base[i,a,"early"]["last"]==base[i,a,"parent"]["last"]
            best=max(len(combined[i,a,k])for k in ("parent","early"))
            added=combined[i,a,"late"]
            worst=0
            for k in ("parent","early"):
                ref=combined[i,a,k]
                cell=dict(seed=i,arm=a,source=k,old=len(ref),later=len(added),repairs=len(added-ref),
                          spoils=len(ref-added),gain=len(added)-len(ref))
                worst=max(worst,cell["spoils"])
                t["moves"].append(cell)
            met=primary[i,a,"late"]["passed"]
            t["decision"].append(dict(seed=i,arm=a,identical=int(early),best=best,
                  actual=len(added),gain=len(added)-best,spoils=worst,
                  timing=int(len(added)-best>=4 and worst<=2),success=met))
        if all((i,a,k)in base for a in FAMILIES for k in extra.MODES):
            x,y=[len(combined[i,a,"late"])for a in ("slots","tied")]
            t["compare"].append(dict(seed=i,circuit=x,gru=y,difference=x-y,margin=int(x-y>=8)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","learning","groups","turns","panels"):t[k]=list(table("flyvaultr",k))
    grade(t)
    for k in ("scores","joint","moves","decision","compare"):assert t[k]==list(table("flyvaultr",k)),k
    print("FLYVAULTR",len(t["fits"]),t["decision"])


if __name__=="__main__":check()
