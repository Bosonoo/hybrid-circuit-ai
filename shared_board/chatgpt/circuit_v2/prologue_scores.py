"""PROLOGUE. Reduce each private tape independently to hashes, counts and matched failures."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prologue as study
from prologue import c
import test_prologue_public as test
import tinker_read as reader
from tinker_read import r,w,s,g,torch,Tokenizer,blue
import report


def one_group(panel,mode,z,group,kind,ids,tok,mask):
    cards=c.deck(panel,mode,z)
    prompts=c.ask(panel,mode,z,ids,kind)
    starts=group["short"]
    data=group["arms"][kind]
    assert data["inputs"]==w.stamp(prompts)
    own=data["record"]
    assert own["first"] is None
    role=kind.split("_")[0]
    respond=role!="single"
    if not respond:
        assert data["source"]is None
    else:
        k=int(role=="tool")
        src=data["source"]
        assert src["start"]==starts[k]["start"]and src["original"]==starts[k]["end"]
        assert src["observed"]==w.stamp(study.feed(starts[k]))
        if kind in c.MAIN or kind.endswith("_twice"):
            assert src["original"]==src["post"]and src["entered"]==src["observed"]
    # Reuse the TINKER event definitions. Only the examiner receives these role labels.
    with patch.object(reader.c,"panel",lambda m,v:cards):
        rows=reader.recount(mode,z,dict(brief=starts,long=own),[prompts],tok,mask)
    stories=list(s.decode(own["story"][0],tok,mask,s.c.CAP))
    brief=[list(s.decode(v,tok,mask,12))for v in starts]
    for j,(v,card,text)in enumerate(zip(rows,cards,stories,strict=True)):
        line=s.score.grade.sentences(text["text"])
        actions=g.action(card,line)
        alt=dict(card,tool=card["bad"],bad=card["tool"])
        broken=g.action(alt,line)
        assert bool(broken)==bool(v["broken"]) and int(bool(actions))==v["right"]+v["wrong"]
        worker_act=int(any(t[2]==1 for t in actions+broken))
        other_act=int(any(t[2]==2 for t in actions+broken))
        earlier=int(s.exact(brief[k][j],card["other"if not k else "bad"]))if respond else 0
        wrong_used=(other_act if role=="person"else int(bool(broken)))if respond else 0
        correct=int(v["worker"if role=="person"else "item"])if respond else 1
        assert not (correct and earlier)
        v.update(panel=panel,arm=kind,start_correct=correct,earlier_wrong=earlier,
             wrong_used=wrong_used,worker_action=worker_act,rival_action=other_act,tool_action=int(bool(actions)),
             legitimate=v["complete"]*correct,question=w.stamp(prompts))
        v["failure"]=test.fail(v)
    return rows


def added(panel,groups,mode,z,kind,ids,tok,mask):
    rows=one_group(panel,mode,z,groups[mode+str(z)],kind,ids,tok,mask)
    brief=groups[mode+str(z)]["short"]
    if kind=="single":
        for v in rows:
            v.update(first=test.ABSENT,other=test.ABSENT,entered=test.ABSENT,receiver=test.ABSENT)
        return rows
    role=kind.split("_")[0]
    index=int(role=="tool")
    alt=c.donor(mode,z,role+"_swap")
    first=study.feed(brief[index])
    other=study.feed(groups[alt[0]+str(alt[1])]["short"][index])
    actual=other if kind.endswith("_swap")else [[3]for _ in first]if kind.endswith("_blank")else first
    mark=groups[mode+str(z)]["arms"][kind]["source"]
    assert w.stamp(actual)==mark["entered"]
    for v,a,b,x in zip(rows,first,other,actual,strict=True):
        v.update(first=w.stamp(a),other=w.stamp(b),entered=w.stamp(x),receiver=mark["start"])
    return rows


def replay(src,out,i):
    prior=out/f"v2tinker_eval{i}"/study.ARM
    old=w.read(prior/"exam.json")["proof"]
    assert old==w.read(prior/"repeat.json")["proof"]
    assert old["new_code"]==reader.code()
    ids=blue.b.encoder(src)
    tok=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
    mask=torch.tensor(w.read(src/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    assert old["mask"]==w.stamp(mask.tolist())
    return prior,old,ids,tok,mask


def baseline(out,orig,ids,tok,mask):
    for mode in c.CHOICES:
        for z in (0,1):
            p=out/(mode+str(z)+"_extra.json")
            ticket=orig["extended"]["samples"][mode+str(z)]
            assert w.digest(p)==ticket["raw"]
            lib=w.read(p)
            view=c.ask("again",mode,z,ids,"single")
            control=reader.cards(mode,z,ids)
            assert view==control[0]
            assert [c.ask("again",mode,z,ids,role)[0]for role in ("person","tool")]==control[1]
            a=dict(record=lib["long"],source=None,inputs=w.stamp(view))
            story=dict(short=lib["brief"],arms=dict(single=a))
            rows=one_group("again",mode,z,story,"single",ids,tok,mask)
            assert all(all(new[k]==v for k,v in origin.items())for new,origin in
                           zip(rows,ticket["rows"],strict=True))
    for mode in c.CHOICES:
        for z in (0,1):
            for q in c.deck("fresh",mode,z):
                for word in ("tool","worker","other","bad"):
                    encoded=ids(q[word])
                    assert len(encoded)<12 and all(mask[v]for v in encoded)


def emit(src,out):
    runs=[]
    examples=[]
    for i in (1,2,3):
        root=out/f"v2prologue{i}"
        if not(root/"repeat.json").exists():continue
        folder,old,ids,tok,mask=replay(src,out,i)
        baseline(folder,old,ids,tok,mask)
        a,b=[w.read(root/(s+".json"))for s in ("exam","repeat")]
        q=a["proof"]
        cfg=q["config"]
        assert q==b["proof"]and cfg["writer"]==old["ref"]["whole"]and cfg["input"]==w.stamp(old)
        assert cfg["code"]==study.details(w,reader)and cfg["pins"]==c.check()==study.PINS
        assert cfg["parent"]==w.digest(folder/"exam.json")and cfg["repeat"]==w.digest(folder/"repeat.json")
        assert q["vocabulary"]==old["mask"] and q["layout"]==old["clock"]
        assert cfg["noise"]==s.RANDOM and q["limits"]==[12,2048]
        assert max(a["seconds"],b["seconds"])<7200
        runs.append(dict(seed=i,writer=cfg["writer"],input=cfg["input"],code=w.stamp(cfg["code"]),
                 exam=w.digest(root/"exam.json"),repeat=w.digest(root/"repeat.json"),
                 again=q["tapes"]["again"]["file"],fresh=q["tapes"]["fresh"]["file"],replay=1,
                 ticks=q["ticks"],peak=max(a["peak"],b["peak"]),heat=max(a["heat"],b["heat"]),
                 seconds=a["seconds"]+b["seconds"]))
        for panel in c.PANELS:
            file=root/(panel+".json")
            groups=w.read(file)
            assert w.digest(file)==q["tapes"][panel]["file"] and w.stamp(groups)==q["tapes"][panel]["tape"]
            for mode in c.CHOICES:
                for z in (0,1):
                    for k in test.versions(panel):
                        rows=added(panel,groups,mode,z,k,ids,tok,mask)
                        examples.extend(dict(seed=i,**x)for x in rows)
    score=test.check_table(examples,runs,test.rows("events","tinker"))
    for k,rows in dict(runs=runs,items=examples,**score).items():
        for j in range(0,len(rows),288):
            report.output(f"prologue_{k}_{j//288+1:03d}.csv",rows[j:j+288])
    print(score["decisions"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    if sys.argv[3:]==["check"]:
        baseline(*replay(src,out,1))
        print("PROLOGUE all archived first stories recounted")
    else:emit(src,out)
