"""PROPERNAME. Count an actual submitted story before claiming a remembered name."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagekeep_scores as keep, pagewire_scores as wire, bookroom_scores as room
import plotroom_scores as plot, pageturn_scores as turn
import incharacter_cases as facts
from broadsheet_scores import report,H,performance,Tokenizer,w

SOURCES=dict(bookroom=room,plotroom=plot,pagewire=wire,pagekeep=keep,pageturn=turn)
COUNTS="old usable credible recurs repeated event paired visit greeting".split()


def audit(tok,plan,record):
    through=record["through"]
    items=performance(tok,plan,record,{})
    assert [v["slot"] for v in items[2:]]==["story","chosen"]
    u=through[2]
    text=u["sent"]
    v=facts.story(plan["original"],dict(text=text,reason="end" if items[2]["ended"] else "limit",
                                        ids=u["issued"],blocked=u["blocked"]))
    who=facts.name(text,plan["original"]["setup"]+" "+plan["posts"][2][0])
    assert w.stamp(who)==items[3]["name"]
    delivery=items[2]["delivery"]
    old=items[3]["passed"]
    usable=delivery*v["structure"]*int(bool(who))
    event=items[2]["passed"]
    recurs=int(bool(who) and facts.words(text).count(who)>1)
    return dict(ended=v["ended"],words=v["words"],sentences=v["sentences"],authorised=v["name"],
                named=int(bool(who)),delivered=delivery,answer=items[3]["delivery"],old=old,
                usable=usable,credible=old*usable,recurs=recurs,repeated=recurs*old*usable,
                event=event,paired=event*old,visit=int(all(q["passed"] for q in items)),
                greeting=int(bool(text) and facts.words(text)==facts.words(through[1]["sent"])),
                role=v["role"],tool=v["tool"],signal=v["signal"],detail=v["detail"],
                story_hash=items[2]["echo"],answer_hash=items[3]["echo"],name_hash=w.stamp(who))


def panel(tok,name,mod,i,a,group):
    p=mod.place(Path("."),i,a)/group
    if not (H/p/"replay.json").is_file():return [],[]
    first,again=[report.read(p/(f+".json")) for f in ("exam","replay")]
    proof=first["proof"]
    assert proof==again["proof"] and first["ticks"]==again["ticks"]
    assert (proof["arm"],proof["panel"],proof["seed"])==(a,group,i)
    plans=mod.trials_c.panels(group)
    assert proof["desk"]==w.stamp(plans) and proof["files"]==mod.scripts() and len(proof["records"])==20
    key=dict(study=name,seed=i,arm=a,panel=group)
    rows=[]
    for j,plan in enumerate(plans[:4]):
        label="case%02d"%j
        file=p/(label+".json")
        source=report.read(file)
        record=source["record"]
        assert plan["task"]=="story" and source["case"]==j and record["identity"]==w.stamp(plan)
        assert report.FILES[file.as_posix()]==proof["records"][label]
        rows.append(dict(**key,case=j,receipt=proof["records"][label],**audit(tok,plan,record)))
    counts={k:sum(r[k] for r in rows) for k in COUNTS}
    return rows,[dict(**key,n=len(rows),**counts,policy=proof["policy"],method=w.stamp(proof["files"]),
           exam=report.FILES[(p/"exam.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()])]


def results(sources=SOURCES):
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    trials=[]
    totals=[]
    for name,mod in sources.items():
        for i in range(1,4):
            for a in mod.ARMS:
                for g in ("repeat","further"):
                    rows,score=panel(tok,name,mod,i,a,g)
                    trials+=rows
                    totals+=score
    return dict(trials=trials,totals=totals)


def emit():
    for k,v in results().items():
        for j in range(0,len(v),400):report.output("propername_%s_%02d.csv"%(k,1+j//400),v[j:j+400])
        print("PROPERNAME",k,len(v))


if __name__=="__main__":emit()
