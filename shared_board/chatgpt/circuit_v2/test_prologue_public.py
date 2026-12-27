"""Portable PROLOGUE recount. Input fields are hashes or counts, never private writing."""
import re,sys,math
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_carriage_public import rows
import prologue as study
from prologue import c

MEASURES=("worker","item","form","ended","right","wrong","tool","broken","cause",
          "clean","specific","active","calc","final","quiet","named","final2","both",
          "complete","legitimate","worker_action","rival_action","tool_action")
EXTRA=("active","calc","final","quiet","named","final2")
CHANGED=("clean","specific","legitimate","form","worker_action","rival_action","tool_action",
         "broken","active","calc","final","quiet","named","final2")
ABSENT="absent"


def fingerprint(x):
    assert re.fullmatch("[0-9a-f]{64}",x)


def versions(panel):
    assert panel in c.PANELS
    return c.ALL if panel=="again"else c.MAIN


def aggregate(tag,group):
    assert len(group)==48
    z={k:sum(int(v[k])for v in group)for k in MEASURES}
    correct=lambda v:int(v["clean"])
    z["replied"]=sum(int(x["start_correct"])for x in group)
    z["initial_and_clean"]=sum(correct(x)*int(x["start_correct"])for x in group)
    z["wrong_carried"]=sum(int(x["earlier_wrong"])*int(x["wrong_used"])for x in group)
    z["earlier_wrong"]=sum(int(x["earlier_wrong"])for x in group)
    z["scene_sets"]=sum(all(correct(x)for x in group if int(x["j"])==j)for j in range(12))
    z["strict_sets"]=sum(all(correct(x)and int(x["start_correct"])for x in group if int(x["j"])==j)
                         for j in range(12))
    z["complete_sets"]=sum(all(int(x["legitimate"])for x in group if int(x["j"])==j)
                             for j in range(12))
    z["words_x2"]=sum(sorted(int(v["words"])for v in group)[23:25])
    causes=Counter(v["failure"]for v in group)
    assert sum(causes.values())==48
    for reason in ("short","actor","instrument","event","form","aside","identity","owner","silence","item","return","ok"):
        z["miss_"+reason]=causes.pop(reason,0)
    assert not causes and z["miss_ok"]==z["legitimate"]
    return dict(**tag,n=48,**z)


def fail(v):
    order=(("start_correct","short"),("worker_action","actor"),("tool_action","instrument"),
           ("cause","event"),("form","form"),("calc","aside"),("active","identity"),
           ("final","owner"),("quiet","silence"),("named","item"),("final2","return"))
    for key,reason in order:
        if not int(v[key]):return reason
    if int(v["broken"]):return "instrument"
    if not int(v["exclusive"]):return "actor"
    assert int(v["legitimate"])
    return "ok"


def contrast(tag,target,base,name):
    assert len(target)==len(base)==48
    tab=dict(**tag,reference=name)
    for key in CHANGED:
        a=[int(x[key])for x in base]
        b=[int(x[key])for x in target]
        up=sum(y and not x for x,y in zip(a,b))
        down=sum(x and not y for x,y in zip(a,b))
        assert sum(b)-sum(a)==up-down
        tab.update({key+"_up":up,key+"_down":down,key+"_net":up-down})
    tab["different"]=sum(x["fingerprint"]!=y["fingerprint"]for x,y in zip(target,base))
    return tab


def check_table(data,runs,archive):
    assert c.check()==study.PINS
    old={(int(row["seed"]),row["mode"],int(row["z"]),int(row["j"])):row for row in archive
         if row["arm"]=="varied"and row["mode"]in c.CHOICES}
    group=defaultdict(dict)
    keys=set()
    for trial in runs:
        i=int(trial["seed"])
        assert i in (1,2,3)and i not in keys
        for k in ("writer","input","code","exam","repeat","again","fresh"):fingerprint(trial[k])
        assert int(trial["peak"])<=13*2**29 and float(trial["heat"])<86 and int(trial["ticks"])>0
        assert 0<float(trial["seconds"])<14400 and int(trial["replay"])==1
        keys.add(i)
    assert keys
    for row in data:
        i,mode,z,j=int(row["seed"]),row["mode"],int(row["z"]),int(row["j"])
        panel,arm=row["panel"],row["arm"]
        assert i in keys and mode in c.CHOICES and z in (0,1)and 0<=j<12 and arm in versions(panel)
        d=group[i,panel,arm]
        assert (mode,z,j)not in d
        d[mode,z,j]=row
        assert all(int(row[k])in (0,1)for k in MEASURES)
        assert int(row["specific"])<=int(row["clean"])<=int(row["cause"])
        assert int(row["clean"])==int(row["exclusive"])*(1-int(row["broken"]))
        assert int(row["complete"])==int(row["clean"])*int(row["both"])
        assert int(row["legitimate"])==int(row["complete"])*int(row["start_correct"])
        assert row["failure"]==fail(row)
        assert int(row["quiet"])+int(row["unsolicited"])==1
        for k in ("first","other","question","fingerprint","tape","short","entered","receiver"):
            if arm=="single"and k in ("first","other","entered","receiver"):
                assert row[k]==ABSENT
            else:fingerprint(row[k])
        if panel=="again"and arm=="single":
            recorded=old[i,mode,z,j]
            assert all(str(row[k])==str(v)for k,v in recorded.items()if k!="arm")
    assert len(data)==48*len(keys)*(len(c.ALL)+len(c.MAIN))
    totals=[]
    changes=[]
    gates=[]
    for i in sorted(keys):
        for panel in c.PANELS:
            items={}
            stats={}
            for arm in versions(panel):
                d=group[i,panel,arm]
                batch=[d[m,z,j]for m in c.CHOICES for z in (0,1) for j in range(12)]
                assert len(batch)==len(d)==48
                for (mode,z,j),v in d.items():
                    common=group[i,panel,"single"][mode,z,j]
                    assert all(v[k]==common[k]for k in ("short","worker","item"))
                    if arm=="single":continue
                    role=arm.split("_")[0]
                    native=group[i,panel,role][mode,z,j]
                    assert all(v[k]==native[k]for k in ("first","receiver","other"))
                    donor=c.donor(mode,z,arm)
                    twin=group[i,panel,role][donor[0],donor[1],j]
                    if arm.endswith("_blank"):assert v["entered"]==c.stamp([3])
                    else:assert v["entered"]==twin["first"]
                    k="worker"if role=="person"else "item"
                    assert int(v["start_correct"])==int(native[k])
                tag=dict(seed=i,panel=panel,arm=arm)
                items[arm]=batch
                stats[arm]=aggregate(tag,batch)
                totals.append(stats[arm])
            for arm in ("person","tool"):
                tag=dict(seed=i,panel=panel,arm=arm)
                current=stats[arm]
                first=stats["single"]
                choices=["single"]+([arm+"_"+r for r in ("swap","blank","twice")]if panel=="again"else [])
                for base in choices:changes.append(contrast(tag,items[arm],items[base],base))
                benefit=int(current["clean"]>=12 and current["clean"]-first["clean"]>=6 and
                    current["scene_sets"]>=2 and 2*current["specific"]>=current["clean"])
                safe=int(all(current[k]>=first[k]for k in EXTRA))
                proven=int(panel=="again"and min(current["clean"]-stats[x]["clean"]for x in choices[1:3])>=4)
                gates.append(dict(**tag,benefit=benefit,protected=safe,
                       isolated=proven if panel=="again"else "",
                       visit=int(current["legitimate"]>=4),
                       useful=int(benefit and safe and current["legitimate"]>=4),
                       words=int(benefit and safe and current["legitimate"]>=4 and proven)
                              if panel=="again"else ""))
    return dict(summary=totals,changes=changes,decisions=gates)


def test():
    x={k:1 for k in MEASURES}
    x.update(start_correct=1,exclusive=1,broken=0)
    assert fail(x)=="ok" and fail(dict(x,start_correct=0))=="short"
    assert fail(dict(x,tool_action=0))=="instrument"and fail(dict(x,quiet=0))=="silence"
    assert fail(dict(x,active=0))=="identity"and fail(dict(x,worker_action=0))=="actor"
    print("PROLOGUE first-error and replay checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if sys.argv[1:]!=["check"]:
        tested=check_table(rows("items","prologue"),rows("runs","prologue"),rows("events","tinker"))
        for k,v in tested.items():
            assert [{key:str(x)for key,x in a.items()}for a in v]==rows(k,"prologue")
        print("PROLOGUE",len(tested["decisions"]),"comparisons verified")
