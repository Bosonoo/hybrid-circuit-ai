"""BOBBIN. Verify headers and paired evidence before grading."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobbin_counts as g
import bobbin_read as runner
import bobbin_train as t
from bobbin_train import u,c,torch,read,sha,ctl,wire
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
            modes=set(g.MODES)if name in g.BOTH else {"normal"}
            assert modes==set(chunk["arms"])
            base=chunk["arms"]["normal"]
            for mode in sorted(modes):
                turns=chunk["arms"][mode]
                active=turns[c.TALE]
                state=base[c.TALE]
                assert all(active[k]==state[k]for k in ("input","signals","bank"))
                assert active["tape"]["start"]==state["tape"]["start"]
                if mode=="sham":assert active==state
                if mode=="pulse":assert active["marker"]==state["marker"]
                for n in range(12):
                    j=b+n
                    roles=deck[j][2]
                    donor=deck[j^(4 if name=="updates"else 2)][2]
                    phone={z:answer(turns[z],n,lex,runner.LIMIT)for z in g.BRANCH if z in turns}
                    if mode=="normal":
                        opening=[answer(record,n,lex,runner.LIMIT) for record in chunk["before"]]
                        row=g.itemize(i,arm,name,mode,j,roles,donor,opening,phone,ref)
                        public["visits"].append(row)
                    public["details"].append(g.inspect(i,arm,name,mode,j,roles,phone[c.TALE],phone["follow"],ref))
    for v in fit["tape"]:
        public["curve"].append(dict(seed=i,arm=arm,
            **{k:v[k]for k in ("j","ticks","live","pieces","marked","cost","grad","prompt","precise","source")},
            **{k:x for k,x in zip(("final_ce","raw_ce","source_ce","write","focus","route","depth"),v["terms"],strict=True)},
            proof=c.pin(v["samples"]),model=v.get("model",""),optimizer=v.get("optim","")))
    public["runs"].append(dict(seed=i,arm=arm,base=cfg["original"],first=cfg["first"],shared=cfg["shared"],floor=cfg["source"]["state"],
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
            print("BOBBIN",i,arm,"verified",flush=True)
    assert table["runs"]
    table.update(g.compare(table))
    export(table,"bobbin")
    g.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
