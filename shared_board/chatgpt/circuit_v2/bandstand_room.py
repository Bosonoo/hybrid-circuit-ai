"""BANDSTAND. Let a person try the frozen writer with a simulated keyboard.

Owner examples are for the editable prompt bar only. No control over the owner's
device, file save, logging of chat, outside service or backup answer path.
"""
from pathlib import Path
import argparse,sys
from threading import Event
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reedroom as ui
import bandstand_run as test
from bandstand_run import model,pin,torch,read,folder,cases
from bandstand_cases import pattern


def line(value):
    value=ui.line(value)
    if not 1<=len(pattern.findall(value))<=52:
        raise ValueError("Use between 1 and 52 words including names.")
    return value


def examples(i):
    rows=[]
    titles=("Story","Earlier cue","Later cue","Reworded","Transfer","Withdrawn",
            "Short visits","New names","With example","Resume","Cancel")
    assert test.check(i)==test.DECK
    # The sample strip presents 288 independent histories. Keep the three
    # device fault injections in the bench. Switching samples starts fresh.
    for panel in test.SETS:
        if panel.startswith("page"):
            group=("direct","early","late","reword","other","cancel").index(panel[4:-1])
            first=12*int(panel[-1])
        else:
            group=6+("earlier","fresh","split","return","cancel").index(panel.rstrip("012"))
            first=16*int(panel[-1])if panel[-1].isdigit()else 0
        for j,task in enumerate(cases(i,panel)[:16]):
            assert task["kind"]=="ordinary"
            title=f"{titles[group]}   /   {(first+j)//2+1:02d} · {'AB'[j%2]}"
            def label(name):
                if name=="return":return "again"
                if name=="pick"and group<6:return "request"
                return name
            entry=tuple((label(name),line(value))for name,value,_ in task["turns"])
            rows.append(dict(name=title,turns=entry))
    assert len(rows)==len({r["name"]for r in rows})==288
    return rows


def settings(k):
    # Identical rendering schedule for every visit, including manual input.
    # The first three environments match the first direct story.
    return dict(scene=2880701+37*k,face=k%2,delay=16*(k%2),drop=False,scatter=True,phrase="",cancel=False)


def receipt(h,i,repeat=True):
    d=folder(h,i)
    identity=read(d/"check.json")
    doc=read(d/"pagedirect0_exam0.json")
    p=doc["proof"]
    assert doc["digest"]==pin(p)and p["task"]==pin(cases(i,"pagedirect0")[0])
    if repeat:
        again=read(d/"pagedirect0_repeat0.json")
        assert again["digest"]==doc["digest"]and again["proof"]==p
    assert identity==p["identity"]and identity["code"]==test.code()
    assert identity["seed"]==i and identity["cases"]==test.DECK and identity["engine"]==str(torch.__version__)
    assert identity["count"]==model.COUNT and identity["lens_words"]==identity["lens_correct"]==401
    return p


def load(h,i):
    # Reject a changed seal before loading any weights.
    d=folder(h,i)
    identity=read(d/"check.json")
    assert read(d/"sealed.json")["sha"]==identity["package"]
    actor,rec,pixels,ref=test.load(h,i)
    assert identity["package"]==rec["sha"]and identity["ref"]==ref
    assert identity["model"]==rec["profile"]["model"]and identity["source"]==rec["profile"]["source"]
    return actor,pixels


def worker(h,i,arm,tasks,notices,frames,stop,shutdown):
    try:
        with torch.no_grad():
            actor,pixels=load(h,i)
            with model.routed(actor.author.net,"slow"):
                # Reuse the same event loop in this isolated application.
                before=ui.room.load
                try:
                    ui.room.load=lambda *_:(actor,pixels)
                    ui.worker(h,i,arm,tasks,notices,frames,stop,shutdown)
                finally:ui.room.load=before
    except Exception:
        notices.put(("failed",None))


@torch.no_grad()
def verify(h,i,proof):
    actor,pixels=load(h,i)
    session=ui.room.Session(actor,pixels)
    stop=Event()
    views=[]
    def show(image,tick,press,draft,done):
        assert image.startswith(b"P6\n800 450\n255\n")and len(image)==1080015
        views.append((tick,press))
    for bad in ("","a\nb","x"*257,"x "*53,"\x00","\u2603"):
        try:line(bad)
        except ValueError:continue
        raise AssertionError("bad input")
    with model.routed(actor.author.net,"slow"):
        prompts=examples(i)[0]["turns"]
        for k,((_,msg),ref)in enumerate(zip(prompts,proof["turns"],strict=True)):
            assert cases(i,"pagedirect0")[0]["turns"][k][2]==settings(k)
            response=session.turn(msg,stop,show)
            assert response==dict(ref,snapshot=None)and response["heard"]==msg
            assert response["up"]and not response["pending"]and session.count==k+1
            if k==0:first=response
        assert len(views)>=3 and all(x[0]<y[0]for x,y in zip(views,views[1:]))
        stop.set()
        try:session.turn(prompts[0][1],stop,show)
        except ui.room.Abandon:pass
        else:raise AssertionError("ignored manual stop")
        assert session.desk is None and session.state.working.speech is None and session.count==0
        stop.clear()
        assert session.turn(prompts[0][1],stop,show)==first
    print("BANDSTAND trial",i,"verified",len(prompts),"turns, reset, abort and actions",len(views),"frames")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("mode",choices=("layout","check","open"))
    parser.add_argument("seed",type=int,choices=(1,2,3))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h,i=args.home,args.seed
    assert ui.bench.Desk is ui.room.bench.Desk is test.Desk
    ui.room.bench=ui.bench
    ui.room.settings=settings
    if args.mode!="layout":proof=receipt(h,i)
    if args.mode=="check":verify(h,i,proof)
    else:ui.window(h,i,"Bandstand",args.mode=="layout",samples=examples(i),run_worker=worker,validate=line)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()
