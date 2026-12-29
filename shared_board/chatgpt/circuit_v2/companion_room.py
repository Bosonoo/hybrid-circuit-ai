"""Try one combined V2.5 study checkpoint in the synthetic keyboard simulator.

The labels below only help a person select a line to edit. A model gets no turn
index, panel, line of text, desired action, history replay or suggested answer.
No capture, OS input, transcript file or network.
"""
from pathlib import Path
from threading import Event
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bandstand_room import line,ui,torch,pin
import pilotdesk_run as pilot
import frontrow_run as front
import gangway_run as forward

import intermission_screen as coupled
from contextlib import contextmanager

AVAILABLE={"Routes":pilot,"Mixed":front,"Forward":forward,"Coupled":coupled}


def episodes(i,study):
    records=[]
    def add(title,pairs):
        turns=tuple((k,line(x))for k,x in pairs)
        assert 3<=len(turns)<=8
        records.append(dict(name=title,turns=turns))
    for j,t in enumerate(pilot.cases.pictures()):
        key=("Next","Final")[j%2]
        add(f"{key} stop   /   {1+j//2:02}",[(k,m)for k,m,_ in t["turns"]])
    labels=dict(near="Next stop",far="Final stop",direct="Story",cancel="Withdrawal")
    for row in front.cases.deck(i):
        n=row["j"]+1
        title=labels[row["scene"]]+f"   /   {n:02}"
        if row["key"]:title="Mixed   /   "+title
        add(title,row["turns"])
    if study in (front,forward,coupled):
        # First pick is the first mixed desk evaluation. The same visit bank
        # is available with every option for voluntary comparisons.
        records.insert(0,records.pop(12+front.cases.optical()[0]))
    assert len(records)==len({x["name"]for x in records})==108
    # Explicit scope challenges for the deployed course. These are prompts to
    # type only. No TRUSS policy, role flag or outcome goes to either author.
    import helmsman_cases as scope
    for j,(base,deck)in enumerate(zip(scope.play("direct"),scope.trials(),strict=True)):
        for f,group in zip(scope.STYLES,deck,strict=True):
            for order,items in enumerate(group):
                for q,text in enumerate(items):
                    tag="ABCD"[2*order+q]
                    name=f"{f.title()}   /   {j+1:02} · {tag}"
                    add(name,(("account",base["start"]),("request",text),("place",base["later"])))
    assert len(records)==len({x["name"]for x in records})==396
    # Reversed visits keep the same facts, withdrawal, story and final question.
    # These editable choices exist only on the lab side of the rendered screen.
    import intermission_cases as reverse
    for n in reverse.SWAPPED:
        row=reverse.deck(i)[n]
        title=f"Reordered   /   {labels[row['scene']]}   /   {row['j']+1:02}"
        add(title,row["turns"])
    assert len(records)==len({x["name"]for x in records})==444
    return records


def opening(i,study):
    if study is pilot:return pilot.cases.pictures()[0]
    assert study in (front,forward,coupled)
    return front.pictures(i)[0]


def schedule(study,k):
    # Same schedule for every visit and for free entry within one course.
    # These two schedules reproduce each checkpoint's first recorded visit.
    origin,stride=(2907401,53)if study is pilot else(2909609,211)
    return dict(scene=origin+stride*k,face=k%2,delay=16*(k%2),drop=False,scatter=True,
                phrase="",cancel=False)


def receipt(h,i,study):
    if study is coupled:
        meta,_=receipt(h,i,front)
        d=coupled.folder(h,i)
        if any(not (d/f"{stage}_{n}.json").is_file()
               for n in range(12)for stage in ("desk","restore")):
            raise RuntimeError("Coupled requires twelve completed simulator replays")
        cfg,examples=coupled.restored(h,i)
        assert len(examples)==12
        assert (cfg["author"],cfg["reference"],cfg["pack"])==(
                meta["model"],meta["reference"],meta["package"])
        return meta,examples[0][0]["proof"]["turns"]
    if study is forward:
        parent,_=receipt(h,i,front)
        # Only check records. None of the prompts or recorded replies initialise a live state.
        assert (h/forward.ROOT/str(i)/"verified.json").is_file()
        cfg,runs=forward.validated(h,i)
        assert cfg["author"]==parent["model"]and cfg["pack"]==parent["package"]
        assert cfg["reference"]==parent["reference"]and cfg["mode"]=="forward"
        return parent,runs[0][0]["proof"]["turns"]
    doc=study.proof(h,i)
    d=study.folder(h,i)
    meta=study.read(d/("optical.json"if study is pilot else"front.json"))
    assert meta["code"]==study.code()and meta["package"]==doc["sha"]
    assert meta["seed"]==i and meta["n"]==study.TOTAL and meta["deck"]==study.DECK
    v,w=(study.sealed(d,0,p)for p in ("exam","repeat"))
    item=v["proof"]
    assert item==w["proof"]and item["meta"]==pin(meta)and item["index"]==0
    assert item["task"]==pin(opening(i,study))
    return meta,item["turns"]


def load(h,i,study):
    meta,turns=receipt(h,i,study)
    args=("joint",)if study is pilot else("returning","joint")
    actor,doc=(front if study is coupled else study).load(h,i,*args)
    if study is coupled:
        actor=coupled.cell.Screen(actor.author,actor.hand,actor.port)
    pixels,ref=study.sim.atlas(h)
    assert meta["reference"]==ref and meta["model"]==study.identity(actor)
    assert meta["package"]==doc["sha"]
    return actor,pixels,turns


@contextmanager
def selected(actor):
    with coupled.cell.linked(actor,"coupled"),coupled.sim.model.routed(actor.author.net,"slow"):
        yield


def context(study,actor):
    if study is coupled:return selected(actor)
    if study is forward:return forward.branch(actor,"forward")
    return study.sim.model.routed(actor.author.net,"slow")


def worker(h,i,arm,tasks,notices,frames,stop,shutdown):
    study=AVAILABLE[arm]
    try:
        with torch.no_grad():
            actor,pixels,_=load(h,i,study)
            with context(study,actor):
                before=ui.room.load
                try:
                    ui.room.load=lambda *_:(actor,pixels)
                    ui.worker(h,i,arm,tasks,notices,frames,stop,shutdown)
                finally:ui.room.load=before
    except Exception:
        notices.put(("failed",None))


@torch.no_grad()
def check(h,i,study,choices):
    actor,pixels,turns=load(h,i,study)
    rendering=opening(i,study)["turns"]
    tester=ui.room.Session(actor,pixels)
    stop=Event()
    frames=[]
    def show(image,tick,press,draft,done):
        assert image.startswith(b"P6\n800 450\n255\n")and len(image)==1080015
        frames.append(tick)
    messages=choices[0]["turns"]
    assert [x[1]for x in messages]==[y[1]for y in rendering]
    start=study.identity(actor)
    with context(study,actor):
        for j,((_,m),ref)in enumerate(zip(messages,turns,strict=True)):
            assert rendering[j][2]==schedule(study,j)==ui.room.settings(j)
            r=tester.turn(m,stop,show)
            assert r==dict(ref,snapshot=None)and r["up"]and not r["pending"]
            assert tester.count==j+1
            if j==0:first=r
        assert frames and all(x<y for x,y in zip(frames,frames[1:]))
        stop.set()
        try:tester.turn(messages[0][1],stop,show)
        except ui.room.Abandon:pass
        else:raise AssertionError("manual abort ignored")
        assert tester.desk is None and tester.state.working.speech is None and tester.count==0
        stop.clear()
        assert tester.turn(messages[0][1],stop,show)==first
    assert start==study.identity(actor)
    print("V2.5 trial",study.__name__,i,len(messages),"turns match, reset, stop, parameters checked",
          len(frames),"frames",sum(x["press"]for x in turns),"presses")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("home",type=Path)
    p.add_argument("mode",choices=("check","open","layout"))
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("course",choices=AVAILABLE)
    args=p.parse_args()
    study=AVAILABLE[args.course]
    h,i=args.home,args.seed
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert ui.bench.Desk is ui.room.bench.Desk is (front if study in (forward,coupled) else study).Desk
    ui.room.bench=ui.bench
    ui.room.settings=lambda k:schedule(study,k)
    choices=episodes(i,study)
    if args.mode=="check":check(h,i,study,choices)
    else:
        if args.mode=="open":receipt(h,i,study)
        ui.window(h,i,args.course,args.mode=="layout",samples=choices,run_worker=worker,validate=line)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()
