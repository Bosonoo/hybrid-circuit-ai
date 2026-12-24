"""SOURCEVIEW. Verify every branch, expose only outcome counts and hashes."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from sourceview_totals import ARMS,NAMES,REPORT,QUIET,ASK,tally
from incharacter_cases import short,name
from lampdesk_cases import panels
from seafold_wire import stamp

HERE=Path(__file__).resolve().parent


def sources(t,i,base,authored=256):
    a=report.read(base/"fit.json")
    b=report.read(base/"repeat.json")
    proof=a["proof"]
    assert b["proof"]==proof
    cfg=proof["spec"]
    assert cfg["seed"]==i and cfg["rate"]==.003 and cfg["epochs"]==16 and cfg["batch"]==32
    assert cfg["turns"][2]==authored and sum(cfg["turns"])==3968
    assert all(sha256((HERE/(k+".py")).read_bytes()).hexdigest()==v for k,v in cfg["script"].items())
    assert set(proof["arms"])=={"bounded","gru","inspect"}
    for arm in ("bounded","gru","inspect"):
        row=proof["arms"][arm]
        assert row["params"]=={"bounded":15580,"gru":15732,"inspect":5632}[arm]
        assert len(row["trace"])==row["updates"]==(512 if arm=="inspect"else 1984)
        assert row["before"]!=row["after"]and row["initial"]>0
        assert all(math.isfinite(x)for pair in row["trace"]for x in pair)
        assert sha256((report.DATA/base/(arm+".f32")).read_bytes()).hexdigest()==row["after"]
        item=row.get("location",{})
        if arm=="inspect":
            assert item["total"]==len(item["correct"])==256
            assert sum(item["correct"])==item["early"]+item["late"]==item["right"]
            for j,v in enumerate(item["correct"]):
                t["locations"].append(dict(seed=i,j=j,sets=2,order=j%2,at=item["answers"][j],right=v))
        t["fits"].append(dict(seed=i,mode=arm,params=row["params"],updates=row["updates"],entry=row["before"],
            final=row["after"],trace=stamp(row["trace"]),initial=row["initial"],loss=row["last"][0],
            stream=row["last"][1],mistakes=row["last"][2],held=item.get("total",0),
            located=item.get("right",0),early=item.get("early",0),late=item.get("late",0),
            decoy=item.get("wrong",0),settings=stamp(cfg),columns=cfg["columns"],course=cfg["forecast"],
            practice=cfg["practice"],reserved=cfg["fresh"],count=cfg["examples"],
            plain=cfg["turns"][0],report=cfg["turns"][1],authored=cfg["turns"][2],
            missed_plain=cfg["errors"][0],missed_report=cfg["errors"][1],missed_authored=cfg["errors"][2],
            fit=report.FILES[(base/"fit.json").as_posix()],repeat=report.FILES[(base/"repeat.json").as_posix()],
            all_seconds=a["seconds"],repeat_seconds=b["seconds"]))
    return cfg


def grade(t,head,task,draft,rows):
    for delay in range(2):
        for q in ASK:
            target=draft["own"]if q in NAMES else task["original"][q]if q in REPORT else "hello"if q=="hello"else ""
            info=rows.get(f"{delay}_{q}")
            if info:
                assert set(info["branches"])==set(info["paths"])==set(ARMS)
                assert info["branches"]["seek"]==info["branches"]["blank"]==info["branches"]["wrong"]
                assert info["paths"]["free"]=="free"and info["paths"]["old"]=="report"
                if "blank"in info["replies"]:assert info["replies"]["blank"]==info["replies"]["free"]
            for a in ARMS:
                answer=None
                if info:
                    route=info["branches"][a]
                    path=info["paths"][a]
                    answer=info["replies"][path]
                    read=info["read"].get(path,{})
                    assert (route==2)==bool(read)
                    assert answer["stopped"]==int(answer["tape"][-1]==3)
                    assert answer["bad"]==sum(answer["invalid"])
                    expected=int(q in REPORT)+2*int(q in NAMES)
                    if a in ("risk","gru"):
                        gate=info["values"]["gru"if a=="gru"else"bounded"]
                        choice=gate["route"]
                        assert route==(choice if choice!=2 else 2*int(gate["risk"]>=.2))
                    val=short(answer["text"])
                    stopped=answer["stopped"]
                    speaking=int(any(x!=3 for x in answer["tape"]))
                    correct=int(stopped and ((not speaking)if q in QUIET else bool(target)and val==target))
                else:route=-1
                row=dict(**head,delay=delay,question=q,mode=a,available=int(bool(info)),
                    route=route,access=int(route==2),read=read.get("read",0)if info else 0,
                    focus=int(route==2 and bool(target)and short(read["entry"])==target),
                    seen=info["visible"]if info else 0,appropriate=int(bool(info)and route==expected),
                    risk=info["values"]["gru"if a=="gru"else"bounded"]["risk"]if info else -1.,
                    confidence=info["confidence"]if info else -1.,stop=stopped if info else 0,
                    speech=speaking if info else 0,blocked=answer["bad"]if info else 0,
                    swap_match=int(bool(info)and q in NAMES and bool(draft["other"])and val==draft["other"]and stopped),
                    right=correct if info else 0,answer=stamp(answer["tape"])if info else "",
                    before=info["start"]if info else "")
                t["scores"].append(row)


def study(t,i,prefix="v2sourceview",authored=256):
    dest=Path(prefix+str(i))
    if not (report.DATA/dest/"repeat.json").exists():return
    config=sources(t,i,dest,authored)
    for group in ("repeat","further"):
        p=dest/group
        if not (report.DATA/p/"replay.json").exists():continue
        x,y=[report.read(p/(k+".json"))for k in ("exam","replay")]
        proof=x["proof"]
        assert y["proof"]==proof and proof["seed"]==i and proof["panel"]==group
        assert all(sha256((HERE/(k+".py")).read_bytes()).hexdigest()==v for k,v in proof["code"].items())
        parents=proof["parents"]
        assert parents["columns"]==config["columns"]
        assert parents["learned"]==report.FILES[(dest/"fit.json").as_posix()]
        assert parents["repeat"]==report.FILES[(dest/"repeat.json").as_posix()]
        src=Path(f"v2pagekeep{i}")/"keep"/group
        one,two=[report.read(src/(k+".json"))["proof"]for k in ("exam","replay")]
        assert one==two and one["policy"]==proof["policy"]
        assert report.FILES[(src/"exam.json").as_posix()]==proof["source"]
        assert report.FILES[(src/"replay.json").as_posix()]==proof["recheck"]
        tasks=panels(group)
        assert one["desk"]==stamp(tasks) and set(proof["cases"])==set("0123")
        t["checks"].append(dict(seed=i,panel=group,ticks=proof["ticks"],policy=proof["policy"],
             exam=report.FILES[(p/"exam.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()],
             loaded=proof["source"],second=proof["recheck"],code=stamp(proof["code"]),
             seconds=x["seconds"],again=y["seconds"]))
        whole=[]
        for j in range(4):
            file=p/f"case{j}.json"
            case=report.read(file)
            assert report.FILES[file.as_posix()]==proof["cases"][str(j)]
            draft=case["draft"]
            whole.append(draft)
            prior=src/("case%02d.json"%j)
            record=report.read(prior)
            assert draft["file"]==report.FILES[prior.as_posix()]==one["records"][prior.stem]
            assert draft["archive"]==record["seal"] and draft["snapshot"]==record["record"]["snapshot"]
            story=record["record"]["through"][2]
            assert draft["submitted"]==story["submitted"] and draft["page"]==(story["sent"]if story["submitted"]else "")
            assert draft["own"]==name(draft["page"],tasks[j]["original"]["setup"]+" "+tasks[j]["posts"][2][0])
            head=dict(seed=i,panel=group,j=j)
            t["drafts"].append(dict(**head,**{k:draft[k]for k in (
              "file","archive","snapshot","submitted","read","admitted","examined","matched","original")},
               opened=int(bool(draft["own"])),duplicate=int(bool(draft["own"])and draft["own"]==draft["other"]),
               greeting=int("aside"in draft and draft["aside"]["stopped"]and short(draft["aside"]["text"])=="hello"),
               conditions=len(case["rows"]),replay=proof["cases"][str(j)]))
            grade(t,head,tasks[j],draft,case["rows"])
        assert all(group0["other"]==whole[j^1]["own"]for j,group0 in enumerate(whole))
    tally(t,i)


def results():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    return t


def emit():
    t=results()
    for k,rows in t.items():
        for j in range(0,len(rows),1000):
            report.output(f"sourceview_{k}_{1+j//1000:02d}.csv",rows[j:j+1000])
    print("SOURCEVIEW",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
