"""DISTAFF. Verify headers and paired evidence before grading."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_counts as g
import distaff_counts as validation
import storyfork_counts as judge
import distaff_read as runner
import distaff_train as t
from distaff_train import ARMS,c,torch,read,sha,ctl,wire
from brocade_report import answer,earlier
from loom_scores import export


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
    assert cfg["original"]==wire.PARENTS[i-1] and cfg["exchange"]==list(t.PINS[i-1])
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
    t.lab.check_manifest(fit["tape"],i,"linked")
    col=3
    lex=ctl.Lexicon(home,i)
    tables=ctl.tests(i)
    assert c.pin(tables)==cfg["pins"][0]
    public["earlier"].extend(earlier(home,proof["legacy"],i,arm,lex))
    for name in c.PANELS:
        deck=tables[name]
        panels=proof["panels"][name]
        for b in range(0,len(deck),12):
            chunk=panels[str(b)]
            assert set(chunk["arms"])=={"normal"}
            turns=chunk["arms"]["normal"]
            for n in range(12):
                j=b+n
                roles=deck[j][2]
                donor=deck[j^(4 if name=="updates"else 2)][2]
                phone={z:answer(turns[z],n,lex,runner.LIMIT)for z in g.g.BRANCH}
                opening=[answer(record,n,lex,runner.LIMIT) for record in chunk["before"]]
                row=g.g.itemize(i,arm,name,"normal",j,roles,donor,opening,phone,ref)
                public["visits"].append(row)
                if name=="familiar":
                    record=proof["probes"][str(b)]
                    cancel=answer(record["no"],n,lex,runner.LIMIT)
                    for kind in judge.PANELS:
                        for index in range(3):
                            pair=record["free"][kind][str(index)]
                            story,after=[answer(z,n,lex,runner.LIMIT)for z in pair]
                            public["trials"].append(judge.verdict(i,arm,kind,j,index,
                                opening[0],story,after,cancel,row["story"],ref))
    for name,deck in g.p.test(i).items():
        for position in g.ORDER:
            for j,(task,_,target)in enumerate(deck):
                batch=proof["prompts"][name][str(j-j%12)]
                def reply(key):return answer(batch[key],j%12,lex,g.SHORTER)
                opening_response=reply(position+"_start")if position!="cold"else None
                direct,later=(reply("direct"),reply("later"))if position=="account"else(None,None)
                public["answers"].append(g.item(i,arm,name,j,position,task,target,reply(position),opening_response,direct,later))
    for v in fit["tape"]:
        public["curve"].append(dict(seed=i,arm=arm,
            **{k:v[k]for k in ("j","ticks","live","pieces","marked","cost","grad","prompt","precise","source")},
            **{k:x for k,x in zip(("final_ce","raw_ce","source_ce","write","focus","route","depth"),v["terms"],strict=True)},
            proof=c.pin(v["samples"]),model=v.get("model",""),optimizer=v.get("optim","")))
    public["runs"].append(dict(seed=i,arm=arm,base=cfg["original"],first=cfg["first"],shared=cfg["shared"],
            aligned=cfg["aligned"],sense=cfg["sense"],prep=cfg["prepared"],floor=cfg["source"]["state"],
            decks=cfg["pins"][0],course=cfg["exchange"][col],encoded=cfg["exchange"][col+1],lessons=cfg["batch"]*cfg["steps"],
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
        compare=[arm for arm in ARMS if (t.place(home,i,arm)/"repeat.json").is_file()]
        if not compare:continue
        ref=g.g.reference(i)
        for arm in compare:
            collect(home,i,arm,ref,table)
            print("DISTAFF",i,arm,"verified",flush=True)
    assert table["runs"]
    table.update(validation.compare(table))
    export(table,"distaff")
    validation.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
