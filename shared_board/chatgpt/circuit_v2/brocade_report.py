"""Rebuild the BROCADE scorecard locally from paired, authenticated free rollouts."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
import brocade_read as runner
import brocade_train as t
from brocade_train import u,c,torch,read,sha,ctl,old,wire
from loom_scores import export


def answer(record,k,lex,limit):
    seq=record["tape"]["ids"][k]
    assert 1<=len(seq)<=limit
    sent=[v for v in seq if v>=0]
    n=len(sent)
    assert n and 3 not in sent[:-1]and(sent[-1]==3 or n==limit)
    assert seq==sent+[-1]*(len(seq)-n)
    raw=record["attempt"][k]
    src=record["routes"][k]
    assert len(raw)==len(src)==len(seq)and all(x==-1 for x in raw[n:]+src[n:])
    assert all(0<=x<4096 and 0<=y<4096 and lex.legal[y] and (x==y or not lex.legal[x])
               for x,y in zip(raw[:n],sent,strict=True))
    assert all(0<=x<ctl.SOURCES for x in src[:n])
    missed=sum(r!=a for r,a in zip(raw[:n],sent))
    assert record["tape"]["bad"][k]==missed
    done=sent[-1]==3
    ids=sent[:-1]if done else sent
    assert all(v>=8 for v in ids)
    return lex.decode(ids),ids,done,raw[:n],src[:n],missed


def earlier(home,pin,i,arm,lex):
    root=home/f"v2blueleaf{i}"/"parent"
    reference=read(root/"ordinary0_answers.json")
    known=read(root/"ordinary0_exam.json")["proof"]
    assert known==read(root/"ordinary0_repeat.json")["proof"]
    assert pin["history"]==wire.stamp(reference)==known["history"]
    assert known["file"]==sha(root/"ordinary0_answers.json")and known["whole"]==wire.PARENTS[i-1]
    prior=old.old.totals(reference)
    assert prior==pin["before"]and pin["after"]==old.old.totals(pin["book"])
    deck=old.case.old.dataset()
    for b in range(16):
        baseline=reference[str(b)]
        group=pin["book"][str(b)]
        table=deck[b*12:b*12+12]
        entries=[list(old.old.decode(x["tape"],lex.t,lex.legal,12))for x in group["steps"]]
        actual=[old.old.judge(r,q)for r,q in zip(table,zip(*entries),strict=True)]
        assert actual==group["rows"]
        for n,(u,v)in enumerate(zip(baseline["rows"],actual,strict=True)):
            assert (u["kind"],u["i"],u["twin"])==(v["kind"],v["i"],v["twin"])
            attempts=[answer(s,n,lex,12)for s in group["steps"]]
            wrong=sum(y[3][0]!=3 and m["quiet"]for m,y in zip(v["marks"],attempts,strict=True))
            yield dict(seed=i,arm=arm,j=12*b+n,kind=v["kind"],former=u["complete"],now=v["complete"],
                       previous_unsafe=u["unwanted"],unsafe=v["unwanted"],blocked=v["blocked"],
                       raw_unsafe=wrong,trace=c.pin(attempts))


def collect(home,i,arm,ref,public):
    d=t.place(home,i,arm)
    exam,repeat=[read(d/f"{p}.json")for p in ("exam","repeat")]
    proof=exam["proof"]
    assert repeat["proof"]==proof and repeat["stamp"]==exam["stamp"]==wire.stamp(proof)
    pin=proof["pin"]
    assert pin["code"]==runner.evidence()and pin["limit"]==runner.LIMIT
    assert pin["seed"]==i and pin["arm"]==arm
    cfg=pin["model"]["cfg"]
    assert cfg["i"]==i and cfg["arm"]==arm and cfg["code"]==t.code()
    assert cfg["original"]==wire.PARENTS[i-1] and cfg["pins"]==list(t.PINS[i-1])
    pre,fit=[read(d/f"{p}.json")for p in ("pre","fit")]
    assert pre["cfg"]==cfg==fit["cfg"]and pre["tape"]==fit["tape"][:110]
    assert fit["repeat"]==10 and fit["upper"]<=3600
    assert pin["model"]["pre"]==sha(d/"pre.json")and pin["model"]["fit"]==sha(d/"fit.json")
    for trial,n in ((pre,100),(fit,ctl.STEPS)):
        record=trial["mark"]
        assert record==read(d/f"step{n}.json")and record["file"]==sha(d/f"step{n}.pt")
        assert record["rows"]==c.pin(trial["tape"][:n])and record["model"]==trial["tape"][n-1]["model"]
    assert pin["model"]["model"]==fit["mark"]["model"]and pin["model"]["last"]==fit["mark"]["file"]
    assert read(d/"awaiting.json")==dict(file=sha(d/"awaiting.pt"),hash=proof["saved"])
    t.lab.check_manifest(fit["tape"],i)
    lex=ctl.Lexicon(home,i)
    tables=ctl.tests(i)
    assert c.pin(tables)==cfg["pins"][0]
    public["earlier"].extend(earlier(home,proof["legacy"],i,arm,lex))
    for name in c.PANELS:
        deck=tables[name]
        panels=proof["panels"][name]
        for b in range(0,len(deck),12):
            chunk=panels[str(b)]
            for mode in sorted(chunk["arms"]):
                turns=chunk["arms"][mode]
                for n in range(12):
                    j=b+n
                    roles=deck[j][2]
                    donor=deck[j^(4 if name=="updates"else 2)][2]
                    opening=[answer(record,n,lex,runner.LIMIT) for record in chunk["before"]]
                    phone={z:answer(turns[z],n,lex,runner.LIMIT)for z in g.BRANCH}
                    row=g.itemize(i,arm,name,mode,j,roles,donor,opening,phone,ref)
                    public["visits"].append(row)
    for v in fit["tape"]:
        public["curve"].append(dict(seed=i,arm=arm,
            **{k:v[k]for k in ("j","ticks","live","pieces","marked","cost","grad","prompt","precise","source")},
            **{k:x for k,x in zip(("final_ce","raw_ce","source_ce","write","focus","route","depth"),v["terms"],strict=True)},
            proof=c.pin(v["samples"]),model=v.get("model",""),optimizer=v.get("optim","")))
    public["runs"].append(dict(seed=i,arm=arm,base=cfg["original"],first=cfg["first"],floor=cfg["source"]["state"],
            decks=cfg["pins"][0],course=cfg["pins"][1],encoded=cfg["pins"][2],lessons=cfg["batch"]*cfg["steps"],
            trainable=cfg["adjust"],parameters=cfg["total"],code=c.pin(cfg["code"]),read=c.pin(pin["code"]),
            observed=sum(v["live"]for v in fit["tape"]),padded=sum(v["ticks"]for v in fit["tape"]),
            restart=fit["repeat"],checkpoint=pre["mark"]["file"],final=fit["mark"]["file"],
            restored=proof["saved"],model=proof["weights"],exam=exam["stamp"],ticks=proof["ticks"],
            replay=sha(d/"repeat.json"),peak=max(z["peak"]for z in (pre,fit,exam,repeat)),
            pre_s=round(pre["total"],2),fit_s=round(fit["total"],2),exam_s=round(exam["seconds"],2),
            matched_s=round(repeat["seconds"],2)))


def run(home):
    table=defaultdict(list)
    for i in range(1,4):
        compare=[arm for arm in u.ARMS if (t.place(home,i,arm)/"repeat.json").is_file()]
        if not compare:continue
        ref=g.reference(i)
        for arm in compare:
            collect(home,i,arm,ref,table)
            print("BROCADE",i,arm,"verified",flush=True)
    assert table["runs"]
    table.update(g.compare(table))
    export(table,"brocade")
    g.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
