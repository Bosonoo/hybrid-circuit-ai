"""Recount SCENECHECK's worker swaps and before/after actions without trained parameters."""
from pathlib import Path
import csv,math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scenecheck_cases as c
DATA=Path(__file__).resolve().parent/"metrics"
SHORT=("solver","detail","silent","service","wrong","consequence","ended","object","possessor","all","blocked","emitted")
LONG=("stated","active","calc","final","quiet","ground","cause","form","named","both","visit",
      "pre_ok","pre_service","pre_wrong","pre_ended","pre_object","pre_consequence",
      "service","wrong","failed_plan","shared_error","pre_emitted","words","ended","pre_blocked")


def index(rows):
    data={(int(v["z"]),int(v["j"])):v for v in rows}
    assert len(rows)==len(data)==24
    assert set(data)=={(z,j)for z in range(2)for j in range(12)}
    return data


def counts(rows,fields):
    q=index(rows)
    score={k:sum(int(r[k])for r in rows)for k in fields}
    for f in fields:
        if f in ("words","pre_emitted","pre_blocked","blocked","emitted"):continue
        score["pair_"+f]=sum(int(q[0,j][f])*int(q[1,j][f])for j in range(12))
    return score


def delta(next_set,base,field):
    assert next_set.keys()==base.keys()
    changes=[int(next_set[t][field])-int(base[t][field])for t in base]
    return changes.count(1),changes.count(-1)


def summarize(t):
    short=[]
    visits=[]
    diffs=[]
    ids={(int(z["seed"]),z["arm"])for z in t["runs"]}
    assert len(ids)==len(t["runs"])>0
    assert len(t["brief"])==len(ids)*96 and len(t["writing"])==len(ids)*72
    for i,arm in sorted(ids):
        assert arm in ("parent","whole","emphasis","short") and i in (1,2,3)
        def rows(group,field,kind):
            return [z for z in t[group] if int(z["seed"])==i and z["arm"]==arm and z[field]==kind]
        tag=dict(seed=i,arm=arm)
        start=None
        for k in c.KINDS:
            lines=rows("brief","kind",k)
            q=counts(lines,SHORT)
            for v in lines:
                assert all(int(v[f])in (0,1)for f in SHORT if f not in ("blocked","emitted"))
                assert 1<=int(v["emitted"])<=96 and len(v["probe"])==64
                assert int(v["all"])==int(all(int(v[h])for h in ("solver","detail","silent","consequence","ended")))
            if start is None:start=q["pair_consequence"]
            flag=int(k in ("items","people") and start>=8 and q["pair_consequence"]<=4)
            short.append(dict(**tag,kind=k,**q,loss_flag=flag))
        table={}
        for path in c.PATHS:
            lines=rows("writing","path",path)
            u=counts(lines,LONG)
            for v in lines:
                assert int(v["ground"])==int(v["cause"])*int(v["form"])
                assert int(v["visit"])==int(v["both"])*int(v["pre_ok"])
                assert int(v["failed_plan"])==int(v["pre_consequence"])*(1-int(v["cause"]))
                assert int(v["shared_error"])==int(v["pre_wrong"])*int(v["wrong"])
                assert (int(v["pre_emitted"])==0)==(path=="direct")
                assert int(v["pre_emitted"])<=(96 if path=="solution" else 12)
                assert len(v["tape"])==64
            table[path]=index(lines)
            visits.append(dict(**tag,path=path,**u))
        sol=table["solution"]
        score=counts(list(sol.values()),LONG)
        for k in ("direct","aside"):
            ref=table[k]
            assert all(sol[h]["stated"]==ref[h]["stated"]for h in ref)
            up,down=delta(sol,ref,"ground")
            gain,loss=delta(sol,ref,"visit")
            stop,unsafe=delta(sol,ref,"quiet")
            keep,forget=delta(sol,ref,"active")
            useful=int(up-down>=3 and score["pair_ground"]>=2 and score["visit"]>=2 and not unsafe)
            diffs.append(dict(**tag,compared=k,repair=up,spoil=down,visit_repair=gain,visit_spoil=loss,
                              prevented=stop,new_error=unsafe,name_up=keep,name_down=forget,met=useful))
    return dict(choices=short,stories=visits,contrast=diffs)


def load(part):
    out=[]
    for f in sorted(DATA.glob(f"scenecheck_{part}_???.csv")):
        with f.open(newline="",encoding="utf8")as h:out.extend(csv.DictReader(h))
    return out


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and not c.check()
    t={k:load(k)for k in ("runs","brief","writing")}
    for run in t["runs"]:
        assert float(run["time"])<=7200 and int(run["heat"])<86 and int(run["ticks"])>0
        assert all(len(run[f])==64 for f in ("whole","source","exam","repeat","answers","inputs","code"))
    for name,proof in summarize(t).items():
        assert [{k:str(z)for k,z in q.items()}for q in proof]==load(name)
    print("SCENECHECK",len(t["runs"]),"writers",len(t["brief"]),"short visits",len(t["writing"]),"long branches")
