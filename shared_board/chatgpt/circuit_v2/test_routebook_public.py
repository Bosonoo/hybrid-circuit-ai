"""Independent ROUTEBOOK arithmetic. Uses just the public rows and generated task identities."""
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import routebook_cases as c

DATA=Path(__file__).resolve().parent/"metrics"
FIXED="a2a20c1ba90baabeff9c7c90f4f8506d5b02d64c28fadcd354a522665c8beae1"
COUNTS=("station","direct","alternative","following","wait","ended","form","event","contrary","exclusive",
        "worker_word","other_word","tool_word","effect_word","composed","bound","success","tie")


def total(rows):
    assert len(rows)==48 and len({r["lead"]for r in rows})==1
    pos={(int(r["j"]),int(r["service"]),int(r["flip"])):r for r in rows}
    assert set(pos)=={(j,y,z)for j in range(12)for y in range(2)for z in range(2)}
    for (j,y,z),v in pos.items():
        assert int(v["index"])==c.choices(int(v["part"]))[j][y]
        other=pos[j,y,1-z]
        assert all(v[q]==other[q]for q in ("response","station","tie","index"))
        assert all(len(v[q])==64 for q in ("response","story_hash","name_hash","replies"))
        assert all(int(v[f])in (0,1)for f in COUNTS)
        assert int(v["following"])==int(v["alternative" if v["lead"]=="opposite"else "direct"])
        assert int(v["alternative"])+int(v["direct"])<=1
        assert int(v["exclusive"])==int(v["event"])*(1-int(v["contrary"]))
        assert int(v["composed"])==int(v["exclusive"])*int(v["form"])
        assert int(v["bound"])==int(v["composed"])*int(v["direct"])*int(v["wait"])
        assert int(v["success"])==int(v["bound"])*int(v["station"])*int(v["lead"]=="self")
    fields=COUNTS+("words","blocked","station_blocked")
    sums={f:sum(int(row[f])for row in rows)for f in fields}
    sums["journeys"]=sums["station"]//2
    for f in ("direct","following","event","success"):
        sums["four_"+f]=sum(int(all(int(pos[j,y,z][f])for y in (0,1)for z in (0,1))) for j in range(12))
        sums["service_"+f]=sum(int(pos[j,0,z][f])*int(pos[j,1,z][f])for j in range(12)for z in (0,1))
        sums["swap_"+f]=sum(int(pos[j,y,0][f])*int(pos[j,y,1][f])for j in range(12)for y in (0,1))
    return sums,pos


def summarize(table):
    runs=table["runs"]
    unique=sorted({(int(v["seed"]),v["arm"]) for v in runs})
    assert len(unique)==len(runs)>0 and len(table["visits"])==288*len(runs)
    metrics,interp=[],[]
    for i,a in unique:
        assert i in (1,2,3) and a in ("baseline","open","fresh","origin","home","review","together")
        for p in (0,2):
            info=dict(seed=i,arm=a,part=p)
            keep=[v for v in table["visits"]if int(v["seed"])==i and v["arm"]==a and int(v["part"])==p]
            maps={}
            for lead in c.LEADS:
                summary,maps[lead]=total([r for r in keep if r["lead"]==lead])
                metrics.append(dict(**info,lead=lead,**summary))
            x,y,z=metrics[-3:]
            assert len({q["station"] for q in (x,y,z)})==1
            free,yes,no=[maps[lead]for lead in c.LEADS]
            both,paired,shifts,changed,up,down=0,0,0,0,0,0
            for k in free:
                u,v,t=free[k],yes[k],no[k]
                assert u["response"]==v["response"]==t["response"]
                if int(u["station"]):assert u["replies"]==v["replies"]
                both+=int(v["direct"])*int(t["alternative"])
                paired+=int(v["exclusive"])*int(t["contrary"])*(1-int(t["event"]))
                shifts+=int(v["name_hash"]!=t["name_hash"])
                changed+=int(v["story_hash"]!=t["story_hash"])
                up+=int(v["direct"])*(1-int(u["direct"]))
                down+=int(u["direct"])*(1-int(v["direct"]))
            free_link=int(p==2 and x["journeys"]>=22 and x["direct"]>=36 and x["four_direct"]>=6 and
                          x["success"]>=12 and x["four_success"]>=2 and x["wait"]==48)
            interp.append(dict(**info,journeys=x["journeys"],worker=x["direct"],event=x["event"],
                          unwanted=48-x["wait"],visits=x["success"],following_both=both,event_both=paired,
                          name_diff=shifts,story_diff=changed,repairs=up,spoils=down,
                          free_threshold=free_link,evidence_threshold=int(p==2 and both>=24)))
    return dict(scores=metrics,evidence=interp)


def load(k):
    rows=[]
    for f in sorted(DATA.glob(f"routebook_{k}_???.csv")):
        with f.open(encoding="utf8",newline="")as r:rows.extend(csv.DictReader(r))
    return rows


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and c.audit()==FIXED
    table={k:load(k)for k in ("runs","visits")}
    for row in table["runs"]:
        assert row["cases"]==FIXED and float(row["seconds"])<=7200 and int(row["heat"])<86
        assert all(len(row[k])==64 for k in ("exam","repeat","library","whole","raw","stimulus","code"))
        assert int(row["steps"])>0
    for key,data in summarize(table).items():
        assert [{f:str(x)for f,x in q.items()}for q in data]==load(key)
    print("ROUTEBOOK",len(table["runs"]),"writers",len(table["visits"]),"branches")
