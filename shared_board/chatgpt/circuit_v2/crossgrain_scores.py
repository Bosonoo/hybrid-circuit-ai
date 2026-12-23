"""Examine verified histories with their original FORESHADOW scoring rules."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import crossgrain_run as r
from crossgrain_run import tasks as c,w
from crossgrain_totals import summarise
import foreshadow_grade as g
from foreshadow_cases import generate
from foreshadow_data import mark,raw
import report
H=report.DATA.resolve()


def exposure(i,tok,record):
    jobs=Counter()
    lines=Counter()
    ids=set()
    for batch in generate(i):
        for visit in batch:
            for q,a,(j,d,_,_) in visit:
                if j>=0:
                    assert j//3!=d//3
                    jobs[j,d]+=1
                lines[q]+=1
                ids.add(tuple(k+8 for k in tok.encode(q).ids))
    assert record["messages"]==mark(raw(sorted(ids))) and sum(lines.values())==31744
    listed=Counter()
    # A setup may be embedded in another turn, including a correction.
    allowed={c.instance(k,f,d,j)["setup"]for k,f,d,_ in c.INDEX for j in range(24)}
    for f in sorted(set(x.split(".")[0]for x in allowed)):
        pool=[x for x in allowed if x.split(".")[0]==f]
        for sentence,number in lines.items():
            if f in sentence:
                for x in pool:
                    if x in sentence:listed[x]+=number
    return jobs,lines,listed


def initial(text):
    words=c.root.words(text)
    def hit(pool):return next((pool.index(x)for x in words if x in pool),-1)
    return (hit([a[0]for a in c.root.JOBS]),hit([a[0]for a in c.root.DEVICES]),
            hit([a[1]for a in c.root.DEVICES]))


def study(t,i,a,dev,tok,exper):
    p=r.place(Path("."),i,a,dev)
    if not(H/p/"replay.json").exists():return
    main=report.read(p/"exam.json")
    second=report.read(p/"replay.json")
    proof=main["proof"]
    assert proof==second["proof"] and proof["seed"]==i and proof["arm"]==a and proof["device"]==dev
    assert proof["code"]==r.methods() and len(proof["cases"])==len(c.INDEX)
    parent,lesson,_,store=r.kit.paths(Path("."),i)
    u=store/("author_"+a)
    witness=report.read(u/"loaded.json")
    assert witness["identity"]==proof["params"] and proof["fit"]==report.FILES[(u/"loaded.json").as_posix()]
    previous=report.read(u/"exam.json")["proof"]
    assert previous["net"]==proof["params"] and witness["checked"]==proof["base"]==report.FILES[(u/"exam.json").as_posix()]
    book=report.read(parent/"queries.json")
    extra=report.read(lesson/"branches.json")
    plan=report.read(lesson/"deck.json")
    assert proof["allowed"]==w.stamp(book["legal"]) and proof["samples"]==w.stamp(book["noise"])
    deck=c.deck(tok,book,extra)
    assert proof["deck"]==w.stamp({c.tag(k):v for k,v in deck.items()})
    if i not in exper:
        corpus=plan
        exper[i]=exposure(i,tok,corpus),g.views(i,corpus["stories"])
    (pairs,texts,listed),practice=exper[i]
    header=dict(seed=i,arm=a)
    t["runs"].append(dict(**header,device=dev,net=proof["params"],method=w.stamp(proof["code"]),
        start=proof["initial"],ticks=proof["ticks"],pieces=proof["deck"],mask=proof["allowed"],
        draws=proof["samples"],cases=w.stamp(proof["cases"]),exam=report.FILES[(p/"exam.json").as_posix()],
        replay=report.FILES[(p/"replay.json").as_posix()],fit=proof["fit"],previous=proof["base"],
        setup=main["ready"],seconds=main["elapsed"],again=second["elapsed"],peak=main["memory"]))
    for index in c.INDEX:
        k,f,d,b=index
        label=c.tag(index)
        file=p/(label+".json")
        entry=report.read(file)
        assert report.FILES[file.as_posix()]==proof["cases"][label]
        orig="%s_%d_%d.json"%(f,d,b)
        before=report.read(u/orig)
        assert report.FILES[(u/orig).as_posix()]==previous["records"][orig]
        def parse(row):
            return {v:list(g.decode(row[v],tok,book["legal"],192 if v=="story"else 12))for v in c.root.BRANCHES}
        x,y=parse(entry),parse(before)
        for l in range(12):
            j=b*12+l
            task=c.instance(k,f,d,j)
            job,tool=task["j"],task["d"]
            story=x["story"][l]
            actions=g.action(tok,task,story,practice)
            emitted=initial(story["text"])
            choice=[z[l]for z in entry["forecast"]]
            assert len(choice)==4 and all(0<=t<12 for t in choice[:3])
            truth=(job,tool,tool)
            asks=[int(g.grade.short(x[s][l],task[s]))for s in g.TASK]
            first=[int(t==m)for t,m in zip(emitted,truth,strict=True)]
            correct=[int(t==m)for t,m in zip(choice[:3],truth,strict=True)]
            old=[z[l]for z in before["forecast"]]
            text_eq=int(story["ids"]==y["story"][l]["ids"])
            ask_eq=int(all(x[v][l]["ids"]==y[v][l]["ids"]for v in g.TASK))
            state_eq=int(deck[index]["context"][l]==deck["within",f,d,b]["context"][l])
            assert state_eq==int(k=="within")
            heard=pairs[job,tool]
            setup=listed[task["setup"]]
            question=sum(texts[task["setup"]+" "+q]for q in task["ask"])
            t["cases"].append(dict(**header,allocation=k,form=f,j=j,d=d,who=job,item=tool,
                seen_group=int(job//3!=tool//3),pair_seen=int(heard>0),account_seen=int(setup>0),
                question_seen=int(question>0),pair_count=heard,setup_count=setup,question_count=question,
                predict_job=correct[0],predict_item=correct[1],predict_effect=correct[2],first_job=first[0],
                first_item=first[1],first_effect=first[2],ask_job=asks[0],ask_tool=asks[1],ask_effect=asks[2],
                direct=int(all(asks)),job=actions["role"],tool=actions["tool"],signal=actions["signal"],
                facts=actions["triple"],event=actions["event"],strict=actions["rigorous"],ending=actions["ended"],
                structure=actions["structure"],action=actions["any_stem"],words=actions["words"],
                masked=int(any(x[q][l]["blocked"]for q in c.root.BRANCHES)),known=int(all(v>=0 for v in emitted)),
                opposite_job=int(choice[0]==c.instance(k,f,d^2,j)["j"]),same_actor_group=int(choice[0]//3==job//3),
                no_job=int(emitted[0]<0),no_item=int(emitted[1]<0),no_effect=int(emitted[2]<0),
                job_head=choice[0],tool_head=choice[1],effect_head=choice[2],first_actor=emitted[0],
                first_tool=emitted[1],first_signal=emitted[2],input_equal=state_eq,heads_equal=int(choice==old),
                text_equal=text_eq,asks_equal=ask_eq,digest=actions["fingerprint"],batch=proof["cases"][label],
                answers=w.stamp([x[q][l]["ids"]for q in g.TASK])))


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    exper={}
    for i in (1,2,3):
        for a in r.ARMS:
            for d in ("cuda","cpu"):study(t,i,a,d,tok,exper)
    t.update(summarise(t["cases"]))
    for name,rows in t.items():
        for j in range(0,len(rows),900):
            report.output("crossgrain_%s_%02d.csv"%(name,j//900+1),rows[j:j+900])
    print("CROSSGRAIN",{k:len(rows)for k,rows in t.items()})


if __name__=="__main__":emit()
