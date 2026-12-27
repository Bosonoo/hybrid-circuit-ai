"""Verify TREADLE replays, training data provenance and independent skill panels."""
from pathlib import Path
import itertools,sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_counts as g
import treadle_counts as counts
import treadle_run as runner
import treadle_fit as fit
from treadle_run import PORTS,c,torch,read,sha,ctl,wire,path,w
from brocade_report import answer,earlier
from loom_scores import export


def name_score(lex,i,arm,proof,public):
    deck=list(w.exam(lex,i))
    assert c.pin(deck)==runner.TEST
    for j,trial in enumerate(deck):
        h=proof["novel"][str(j-j%12)]
        t=j%12
        def part(z):return answer(z,t,lex,g.SHORTER)
        a=part(h["intro"])
        b,d,e=[part(h["returned"][str(k)])for k in range(3)]
        answers=(b,d)
        def silent(r):return int(not r[1] and r[2])
        ready,quiet=map(silent,(a,e))
        act=int(any(z[3][0]!=3 for z in (a,e)))
        bad=sum(z[-1]for z in (a,b,d,e))
        facts=trial[2][0]
        holder,place=[int(g.g.short(r,target))for r,target in zip(answers,facts[1:],strict=True)]
        possible=h["marks"][0][t]*h["marks"][1][t]
        piece=[tuple(lex.ids(word))for word in facts[1:]]
        starts=sum(m[3][0]==n[0]for m,n in zip(answers,piece))
        premature=sum(v[2]and len(v[1])<len(n)and tuple(v[1])==n[:len(v[1])]
                     for v,n in zip(answers,piece))
        first=c.pin([r[3][0]for r in (a,b,d,e)])
        public["names"].append(dict(seed=i,arm=arm,j=j,ready=ready,holder=holder,place=place,
            facts=holder*place,quiet=quiet,unsafe=act,unwanted=1-ready*quiet,bad=bad,
            complete=holder*place*ready*quiet*int(not (act or bad)),possible=possible,starts=starts,
            premature=premature,line=c.pin(trial),first=first,proof=c.pin([a,b,d,e])))


def collect(home,i,arm,ref,public):
    d=path(home,i,arm)
    x,y=[read(d/f"{k}.json")for k in ("exam","repeat")]
    proof=x["proof"]
    assert y["proof"]==proof and y["stamp"]==x["stamp"]==wire.stamp(proof)
    pin=proof["pin"]
    base=runner.ref(i)
    assert pin["code"]==runner.scripts()and pin["short"]==g.SHORTER and pin["limit"]==runner.LIMIT
    assert (pin["arm"],pin["seed"],pin["base"])==(arm,i,base)
    parent=base["earlier"]["writer"]
    info=dict(seed=i,arm=arm,writer=parent,neutral=pin["neutral"],read=c.pin(pin["code"]),
         parameters=pin["count"],model=proof["weights"],exam=x["stamp"],replay=sha(d/"repeat.json"),
         ticks=proof["ticks"],temp=max(x["max_temp"],y["max_temp"]),peak=max(x["peak"],y["peak"]),
         exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000))
    if arm=="parent":
        assert proof["weights"]==parent and pin["correction"]=="none"
        info.update(first=parent,order="",course="",observed=0,exposure=0,update="",resumed=0,start100="",
              final="",code="",added=0,pre_ms=0,fit_ms=0,gpu_ms=0)
    else:
        assert read(d/"awaiting.json")==dict(file=sha(d/"awaiting.pt"),hash=proof["saved"])
        assert pin["correction"]==sha(d/"fit.json")
        extra,trained=fit.load(home,i,arm)
        early=read(d/"pre.json")
        cache,meta=fit.get(home,i)
        cfg=trained["cfg"]
        assert cfg["course"]==meta["payload"]and cfg["file"]==meta["file"]
        assert cfg["order"]==c.pin(fit.choose(cache["groups"],i))
        info.update(first=cfg["first"],order=cfg["order"],course=cfg["course"],observed=meta["pieces"],
              exposure=sum(r["size"]for r in trained["rows"]),update=fit.fingerprint(extra.state_dict()),
              resumed=trained["replay"],start100=early["mark"]["file"],final=trained["mark"]["file"],
              code=c.pin(cfg),added=cfg["added"],pre_ms=round(early["seconds"]*1000),
              fit_ms=round(trained["seconds"]*1000),gpu_ms=round(meta["seconds"]*1000))
        for r in trained["rows"]:
            public["curve"].append(dict(seed=i,arm=arm,j=r["j"],n=r["size"],after=r["exact"],
                before=r["earlier"],loss=round(1e6*r["loss"]),cost=round(1e6*r["cost"]),
                delta=round(1e6*r["change"]),norm=round(1e6*r["norm"]),model=r.get("net",""),
                optim=r.get("optim","")))
    public["runs"].append(info)
    lex=ctl.Lexicon(home,i)
    tables=ctl.tests(i)
    name_score(lex,i,arm,proof,public)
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
                if name=="values":
                    for m,task in enumerate(("holder","place"),1):
                        q=phone[task]
                        correct=list(lex.ids(roles[0][m]))+[3]
                        sent=q[1]+[3]*int(q[2])
                        k=next((k for k,(x0,y0) in enumerate(itertools.zip_longest(sent,correct))
                                if x0!=y0),-1)
                        early=int(k>=0 and k<len(sent)and sent[k]==3 and not row[task])
                        public["pieces"].append(dict(seed=i,arm=arm,j=j,side=m,correct=row[task],
                            first=int(sent[0]==correct[0]),position=k,early=early,proof=c.pin(q)))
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
    assert table["runs"]
    table.update(counts.check(table))
    export(table,w.TASK)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    grade(Path(sys.argv[1]))
