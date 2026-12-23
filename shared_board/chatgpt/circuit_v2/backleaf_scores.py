"""Private source verification and anonymous BACKLEAF results."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backleaf_run as run
from backleaf_run import w,book
from backleaf_totals import counted,QUESTIONS,MODES,PANELS
from incharacter_cases import name,short
from tokenizers import Tokenizer
import report

H=report.DATA


def seal(value):
    return w.stamp(value)if value else ""


def panel(t,tok,a,i,p):
    path=Path(f"v2backleaf{a}{i}")/p
    if not (H/path/"replay.json").exists():return
    data=report.read(path/"exam.json")
    other=report.read(path/"replay.json")
    x=data["proof"]
    assert x==other["proof"]and x["files"]==run.scripts()
    assert x["seed"]==i and x["arm"]==a and x["panel"]==p and x["limit"]==192
    parent=book.place(Path("."),i,a)
    port=report.read(parent/"port.json")
    assert port["policy"]==x["policy"]==book.policy.b.sha(H/parent/"bundle.npz")
    assert port["files"]==book.scripts() and port["face"]==x["face"]
    work=parent/p
    old=report.read(work/"replay.json")["proof"]
    assert old["policy"]==x["policy"]and old["files"]==port["files"]
    assert old["atlas"]==x["atlas"]and old==report.read(work/"exam.json")["proof"]
    plans=book.trials.panels(p)
    assert old["desk"]==w.stamp(plans)
    key=dict(arm=a,seed=i,panel=p)
    t["study"].append(dict(**key,policy=x["policy"],method=w.stamp(x["files"]),face=x["face"],
        prior=w.digest(H/work/"replay.json"),exam=w.digest(H/path/"exam.json"),
        replay=w.digest(H/path/"replay.json"),ticks=x["ticks"],seconds=data["seconds"],again=other["seconds"]))
    docs=[]
    answers=[]
    bases=[]
    assert len(x["items"])==4
    for j in range(4):
        file=f"case{j:02d}"
        sheet=work/(file+".json")
        rec=report.read(sheet)
        proof=old["records"][file]
        assert proof==w.digest(H/sheet)and rec["seal"]==w.digest(H/work/(file+".npz"))
        visit=rec["record"]
        assert visit["identity"]==w.stamp(plans[j])
        tape=visit["through"]
        docs.append(tape[2]["sent"])
        z=plans[j]
        chosen=name(docs[-1],z["original"]["setup"]+" "+z["posts"][2][0]).casefold()
        answers.append(dict(original=chosen,new=chosen,job=z["original"]["job"],
                              tool=z["original"]["tool"],quiet=""))
        f=f"story{j}.json"
        item=report.read(path/f)
        assert w.digest(H/path/f)==x["items"][f]
        assert item["source"]==dict(key=j,file=rec["seal"],earlier=proof,
            replay=w.digest(H/work/"replay.json"),snapshot=visit["snapshot"])
        assert len(item["rows"])==40
        for k,branch in enumerate((item["written"],item["rows"]["0_none_original"]),2):
            assert branch["tape"]==tape[k]["issued"]and branch["text"]==tape[k]["sent"]
            assert branch["tape"][-1]==3 and branch["bad"]==tape[k]["blocked"]
        bases.append(item)
        greeting=item["greeting"]
        t["stories"].append(dict(**key,j=j,source=proof,earlier=rec["seal"],
            snapshot=visit["snapshot"],receipt=x["items"][f],document=w.stamp(docs[-1]),
            length=len(docs[-1]),chosen=seal(chosen),state=item["written"]["end"],
            matched=1,glyph=item["glyphs"],greeting=w.stamp(greeting["tape"]),
            ended=int(greeting["tape"][-1]==3),
            polite=int(greeting["tape"][-1]==3 and short(greeting["text"])=="hello"),
            diverted=greeting["end"]))
    for j,v in enumerate(bases):
        root=dict(**key,j=j)
        blank=dict(exact=1,characters=0,section=0)
        assert set(v["inspected"])==set(MODES[1:])
        for k,z in v["inspected"].items():
            page={"other":docs[j^1],"own":docs[j],"empty":""}[k]
            assert z["characters"]==len(page)and z["source"]==w.stamp(page)
            assert z["look"]==(len(page)+255)//256
            assert z["exact"]==int(z["source"]==z["light"])
            t["pages"].append(dict(**root,mode=k,**z))
        for delay,k,f in product((0,1),MODES,QUESTIONS):
            r=v["rows"][f"{delay}_{k}_{f}"]
            tape=r["tape"]
            page=v["inspected"].get(k,blank)
            assert r["before"]==(v["greeting"]if delay else v["written"])["end"]
            if k=="none":assert r["stem"]==r["before"]
            assert all(8<=n<4096 for n in tape[:-1])
            assert r["text"]==tok.decode([n-8 for n in tape if n>=8])
            ended=int(tape[-1]==3)
            assert ended or len(tape)==192
            wanted=answers[j][f]
            donor=answers[j^1][f]
            value=short(r["text"])
            blank_reply=int(tape==[3])
            correct=int(ended and (blank_reply if f=="quiet"else bool(wanted)and value==wanted))
            t["rows"].append(dict(**root,delay=delay,mode=k,task=f,target=seal(wanted),
                donor=seal(donor),assigned=int(bool(wanted)),
                distinct=int(bool(wanted and donor and wanted!=donor)),
                exact=page["exact"],characters=page["characters"],cost=0 if k=="none"else page["section"]+2,
                **{g:r[g]for g in ("before","stem","view","heard","start","end","confidence","entropy","bad")},
                n=len(tape),ended=ended,issued=w.stamp(tape),reply=seal(value),blank=blank_reply,right=correct))


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for a,i in product(("live","linked"),range(1,4)):
        for p in PANELS:panel(t,tok,a,i,p)
        counted(t,a,i)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output(f"backleaf_{k}_{j//700+1:02d}.csv",rows[j:j+700])
    print("BACKLEAF",{k:len(v)for k,v in t.items()})


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    emit()
