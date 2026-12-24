"""CLEARKEY. Replay the logged first action and all-zero control on the saved simulator."""
from pathlib import Path
import sys
import json
import copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_scores import report,H,performance,Tokenizer,w
from broadsheet_run import world,surface,original
import lampdesk_cases as trials
import clearkey_totals as count


def simulate(bank,scene,notice,command):
    sim=world.Desk.restored(bank,copy.deepcopy(scene))
    assert sim.focus and sim.down and sim.which()==sim.clicked and 0<=sim.clicked<48
    start=sim.clicked
    sim.break_in(notice)
    assert sim.which()==start
    applied,typed,missed=sim.applied,sim.typed,sim.missed
    sim.step(command)
    return dict(start=start,finish=sim.which()if sim.which()is not None else -1,
           released=int(not sim.down),immediate=sim.applied-applied,
           entered=sim.typed-typed,lifted=sim.missed-missed)


def validate(bank,scene,notice):
    idx=scene["mapping"].index(scene["clicked"])
    x,y=scene["spots"][idx]
    zero=np.zeros(3)
    for dx in (0.,11.99,12.):
        fixed=dict(scene,x=x+dx,y=y)
        z=simulate(bank,fixed,notice,zero)
        assert z["immediate"]==z["released"]==z["entered"]==1
    move=simulate(bank,dict(scene,x=x+12.,y=y),notice,np.array([.02,0.,0.]))
    assert move["finish"]==-1 and move["lifted"]==1 and move["immediate"]==0
    pressed=simulate(bank,scene,notice,np.array([0.,0.,1.]))
    assert not pressed["immediate"] and not pressed["released"]
    return 5


def examine(rows,tok,bank,i,a,p):
    if a=="linked":path=Path(f"v2bookroomlinked{i}")
    elif a in ("keep","local"):path=Path(f"v2pagekeep{i}")/a
    else:path=Path(f"v2pagewire{i}")/a
    path/=p
    if not (H/path/"replay.json").exists():return
    first,second=[report.read(path/(name+".json"))for name in ("exam","replay")]
    proof=first["proof"]
    assert proof==second["proof"] and proof["seed"]==i and proof["panel"]==p and proof["arm"]==a
    assert all(w.digest(Path(__file__).with_name(f+".py"))==v for f,v in proof["files"].items())
    plans=trials.panels(p)
    assert w.stamp(plans)==proof["desk"]
    group=[]
    for j,task in enumerate(plans):
        label="case%02d"%j
        case=path/(label+".json")
        item=report.read(case)
        assert proof["records"][label]==report.FILES[case.as_posix()]
        record=item["record"]
        assert record["identity"]==w.stamp(task)
        marks=performance(tok,task,record,{})
        group.append((item,record,marks,int(all(x["passed"]for x in marks))))
    strict=sum(data[-1]for data in group[:16])
    for j in range(12,16):
        item,record,marks,passed=group[j]
        other,right,control,peer=group[j+4]
        assert record["snapshot"]==right["snapshot"]and marks[0]["actions"]==control[0]["actions"]
        assert right["held"]==record["held"]
        z=record["through"][1]
        case="case%02d"%j
        file=H/path/(case+".npz")
        assert item["seal"]==w.digest(file)
        with np.load(file,allow_pickle=False)as data:arrays=dict(data)
        assert original.stamp(arrays)==record["snapshot"]
        scene=json.loads(arrays["control"].tobytes())["scene"]
        assert int(scene["down"])==record["held"] and scene["time"]==record["boundary"]
        assert not passed
        action=np.asarray(z["first"],dtype=np.float64)
        steps=dict(start=-1,finish=-1,released=0,immediate=0,entered=0,lifted=0)
        zeroed=dict(immediate=0,entered=0)
        checks=0
        if record["held"]:
            notice=plans[j]["posts"][1][0]
            checks=validate(bank,scene,notice)
            steps=simulate(bank,scene,notice,action)
            zeroed=simulate(bank,scene,notice,np.zeros(3))
            assert zeroed["immediate"]==zeroed["entered"]==zeroed["released"]==1
            assert steps["released"]==int(z["unlock"]==1)
            assert z["typed"]>=steps["entered"] and z["applied"]>=steps["immediate"]
            if z["active"]<=1 and z["unlock"]==1 and not z["pressed"]:
                assert steps["entered"]==z["typed"] and steps["immediate"]==z["applied"]
        correction=z["missing"]-scene["missed"]-steps["lifted"]
        assert correction>=0
        key=dict(seed=i,arm=a,panel=p,case=j,base=strict,checks=checks,
                 exam=report.FILES[(path/"exam.json").as_posix()],replay=report.FILES[(path/"replay.json").as_posix()],
                 policy=proof["policy"],snapshot=record["snapshot"],archive=item["seal"],
                 event=proof["records"][case],twin=proof["records"]["case%02d"%(j+4)])
        expected=("cut","unlock","active","motion","accepted","edge","pressed","visible",
                  "typed","blocked","issue","applied","attempts","fields","waiting","submitted","doubled")
        rows.append(dict(**key,passed=passed,held=record["held"],peer_pass=peer,
                    other_pass=int(all(marks[k]["passed"]for k in (0,2,3))),go=control[1]["passed"],
                    neutral_applied=zeroed["immediate"],neutral_typed=zeroed["entered"],**steps,
                    x=float(action[0]),y=float(action[1]),pressure=float(action[2]),
                    issued=len(z["issued"]),still=int(z["reason"]=="still"),ending=z["held"],
                    raw=marks[1]["raw"],effect=marks[1]["effect"],missing=correction,
                    **{k:z[k]for k in expected}))
    return count.summary(rows,i,a,p)


def results():
    rows=[]
    score=[]
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    bank,_=surface.atlas(H)
    assert count.negative()==19
    for i in (1,2,3):
        for p in ("repeat","further"):
            for a in count.ARMS:
                result=examine(rows,tok,bank,i,a,p)
                if result is not None:score.append(result)
    return rows,score


def emit():
    rows,totals=results()
    report.output("clearkey_items.csv",rows)
    report.output("clearkey_summary.csv",totals)
    print("CLEARKEY",len(rows),len(totals))


if __name__=="__main__":emit()
