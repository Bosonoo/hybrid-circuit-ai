"""R3VIEW. Test the local window and six real single-user CPU sessions."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import memory_session as engine
from sight import Cards,SAMPLES,Board,send,positions,raster,MANUAL,SALT,TOUCH,STOP,SIDE
from ink_report import replay,geometry
from link_lesson import OUT,save,TAGS
from topic_report import write

CODE="R3VIEW"
NAME="Your dog's name is Virello."
NEW="Your dog's name is Tosniva."


def controls(view):
    from sight_lab import geometry as dimensions
    assert view.model.tag=="C1"
    view.testing=True
    root=view.root
    root.update_idletasks()
    first=view.model.dump()
    for val in (first[:-1],first+b"x",first[:56]+bytes([first[56]^1])+first[57:],
                first[:20]+bytes([first[20]^1])+first[21:]):
        try:
            view.model.restore(val)
        except ValueError:
            pass
        else:
            raise RuntimeError("Damaged state accepted")
        assert first==view.model.dump()
    parent=engine.HOME
    folder=parent/CODE
    folder.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as d:
        engine.HOME=Path(d)
        try:
            def click(key):
                assert view.actions[key]["state"]=="normal"
                view.actions[key].invoke()
            tests=[]
            def send_button(key):
                previous=view.receipt
                click(key)
                assert view.entry.get()==dict(SAMPLES)[key]
                click("Send")
                deadline=time.monotonic()+60
                while view.busy():
                    assert time.monotonic()<deadline
                    root.update()
                    root.tk.call("after",5)
                assert view.receipt is not None and view.receipt is not previous
                tests.append(view.receipt)
            click("Resume latest")
            assert "No saved" in view.note.get()
            click("New cards")
            assert view.cards.idx==1
            click("Sketch")
            k,u,v=dimensions(view.canvas,10)
            def mouse(x,y):
                return SimpleNamespace(x=u+(x+.5)*k,y=v+(y+.5)*k)
            view.down(mouse(*MANUAL[0]))
            for p in MANUAL[1:]:
                view.drag(mouse(*p))
            view.up(mouse(*MANUAL[-1]))
            assert torch.equal(view.cards.images[0],raster(MANUAL))
            click("New")
            assert view.model.dump()==first
            view.point(0)
            send_button("Teach a name")
            taught=view.cards.images[0].clone()
            click("Shuffle")
            assert view.cards.mark is None
            view.point(2)
            assert torch.equal(view.cards.images[2],taught)
            send_button("Identify")
            click("Blank")
            assert not view.cards.now().any()
            send_button("Draw")
            send_button("Rename")
            click("Save")
            snapshot=view.model.dump()
            send_button("Draw again")
            expected=view.model.dump()
            click("New")
            click("Resume latest")
            assert not view.cards.shown and snapshot==view.model.dump()
            send_button("Draw again")
            assert expected==view.model.dump() and tests[-1]==tests[-2]
            send_button("Old name")
            files=list(engine.HOME.rglob("*.cstate"))
            assert len(files)==1 and files[0].read_bytes()==snapshot
            result=dict(samples=tests,buttons=sorted(view.actions),mouse_points=len(MANUAL),
                        case_count=4,match=True,private_bytes=len(snapshot))
            save(OUT/CODE/"controls.json",result)
            print("controls passed",result["private_bytes"],len(result["buttons"]))
            for p in tests:
                print(p["line"],p["answer"],int(p["go"]),flush=True)
        finally:
            engine.HOME=parent


def exercise(session,deck,num):
    deck.deck(num)
    if num==6:
        deck.insert(MANUAL)
    session.clear()
    original=deck.images[0].clone()
    results=[]
    def submit(j):
        p=send(session,SAMPLES[j][1],deck.now())
        results.append(p)
    submit(0)
    deck.rearrange()
    deck.point(2)
    assert torch.equal(original,deck.images[2])
    submit(1)
    deck.blank()
    submit(2)
    submit(3)
    stored=session.dump()
    submit(4)
    expected=session.dump()
    session.clear()
    session.restore(stored)
    assert session.dump()==stored
    submit(4)
    same=session.dump()==expected and results[-1]==results[-2]
    submit(5)
    return dict(index=num,same=same,stream=results)


def grade(record):
    d=Cards()
    result=[]
    assert len(record["visits"])==7 and record["salt"]==SALT
    for num,test in enumerate(record["visits"]):
        assert test["index"]==num
        d.deck(num)
        if num==6:
            d.insert(MANUAL)
        p=d.images[0]
        i=p[1].flatten().argmax().item()
        aim=torch.tensor([[[i%SIDE,i//SIDE]]])
        events=test["stream"]
        assert len(events)==7 and all(t["line"]==SAMPLES[m][1] for t,m in zip(
             events,(0,1,2,3,4,4,5),strict=True))
        match=events[4]==events[5] and test["same"]
        def line(index,ref):
            return events[index]["answer"]==ref and not events[index]["cap"]
        def ink(index):
            current=events[index]
            view=SimpleNamespace(start=torch.tensor([current["start"]]),paths=aim)
            outcome,mark,_,_,_=replay([current["film"]],view,"open")
            tied=geometry(outcome,mark,p[0][None])
            check=torch.zeros_like(mark)
            for x,y,down in positions(current):
                if down:
                    check[0,y,x]=1
            assert torch.equal(check,mark)
            return bool(tied["success1"][0]),bool(tied["exact"][0])
        one,exact=ink(2)
        two,fresh=ink(4)
        result.append(dict(identified=line(1,NAME),first=one,corrected=two,
                      stale=str(TOUCH) not in events[6]["film"],restored=match,
                      exact=exact,new_exact=fresh,first_said=line(2,NAME),
                      corrected_said=line(4,NEW),declined=line(6,"I don't know.")))
    total={k:sum(int(x[k]) for x in result) for k in result[0]}
    ok=total["restored"]==7 and all(total[k]>=6 for k in ("identified","first","corrected","stale"))
    return dict(counts=total,passed=ok,each=result)


def run(tag):
    torch.set_num_threads(1)
    model=Board(tag)
    scene=Cards()
    checks=[]
    for i in range(7):
        checks.append(exercise(model,scene,i))
        print(tag,i+1,"of 7",flush=True)
    record=dict(tag=tag,version=model.identity.hex(),size=model.size,parts=model.parts,
                visits=checks,salt=SALT)
    record.update(grade(record))
    save(OUT/CODE/(tag+".json"),record)
    print(tag,record["counts"],record["passed"],flush=True)


def report():
    rows=[]
    for tag in TAGS:
        data=json.loads((OUT/CODE/(tag+".json")).read_text())
        assert data["tag"]==tag
        info=grade(data)
        assert all(data[k]==val for k,val in info.items())
        rows.append(dict(model=tag[0],seed=tag[1],**info["counts"],passed=int(info["passed"])))
        if tag=="C1":
            ui=json.loads((OUT/CODE/"controls.json").read_text())
            assert ui["samples"]==data["visits"][0]["stream"] and ui["match"]
    write(OUT/CODE/"per_panel.csv",rows)
    for r in rows:
        print(r)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--jobs",nargs="+",choices=TAGS,default=[])
    ap.add_argument("--report",action="store_true")
    options=ap.parse_args()
    for name in options.jobs:
        run(name)
    if options.report:
        report()
