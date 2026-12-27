"""FARTHREAD. Authenticate each continuation and recover the anonymous answer scores."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_counts as g
import farthread_speech as speech
import farthread_run as runner
import farthread_fit as fit
from farthread_fit import path,ref,cases
from farthread_run import PORTS,c,torch,read,sha,ctl,wire
from brocade_report import answer,earlier
from loom_scores import export


def collect(home,i,arm,ref,public):
    d=path(home,i,arm)
    x,y=[read(d/f"{k}.json")for k in ("exam","repeat")]
    proof=x["proof"]
    assert y["proof"]==proof and y["stamp"]==x["stamp"]==wire.stamp(proof)
    pin=proof["pin"]
    base=fit.ref(i)
    assert pin["code"]==runner.scripts()and pin["short"]==g.SHORTER and pin["limit"]==runner.LIMIT
    assert (pin["arm"],pin["seed"],pin["base"])==(arm,i,base)
    if arm=="parent":
        assert proof["weights"]==base["writer"]and pin["correction"]=="none"
        weights=base["writer"]
    else:
        assert read(d/"awaiting.json")==dict(file=sha(d/"awaiting.pt"),hash=proof["saved"])
        assert pin["correction"]==sha(d/"fit.json")
        extra,_=fit.load(home,i,arm)
        weights=fit.fingerprint(extra.state_dict())
    public["runs"].append(dict(seed=i,arm=arm,writer=base["writer"],weights=weights,neutral=pin["neutral"],
        code=c.pin(pin["code"]),combined=proof["weights"],coefficients=pin["count"],ticks=proof["ticks"],
        exam=x["stamp"],replay=sha(d/"repeat.json"),max_temp=max(x["max_temp"],y["max_temp"]),
        peak=max(x["peak"],y["peak"]),exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    lex=ctl.Lexicon(home,i)
    tables=ctl.tests(i)
    for j,(task,_,target)in enumerate(cases.controls(i)):
        for mode in speech.CHECK:
            branch=proof["bridge"][str(j-j%12)][mode]
            output=answer(branch,j%12,lex,g.SHORTER)
            row=g.item(i,arm,"bridged",j,"cold",task,target,output)
            row["position"]=mode
            public["bridged"].append(row)
    if arm=="parent":
        assert not proof["panels"] and proof["prompts"]is None and proof["legacy"]is None
        return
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
    for name,deck in g.p.test(i).items():
        for position in g.ORDER:
            for j,(task,_,target)in enumerate(deck):
                batch=proof["prompts"][name][str(j-j%12)]
                def reply(key):return answer(batch[key],j%12,lex,g.SHORTER)
                opening_response=reply(position+"_start")if position!="cold"else None
                direct,later=(reply("direct"),reply("later"))if position=="account"else(None,None)
                public["answers"].append(g.item(i,arm,name,j,position,task,target,reply(position),opening_response,direct,later))


def grade(home):
    table=defaultdict(list)
    for i in range(1,4):
        if not all((path(home,i,a)/"repeat.json").exists()for a in PORTS):continue
        ref=g.g.reference(i)
        for a in PORTS:collect(home,i,a,ref,table)
    table.update(speech.totals(table))
    export(table,"farthread")
    speech.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    grade(Path(sys.argv[1]))
