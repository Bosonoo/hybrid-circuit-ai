"""PAVILION. Per-visit readout and anonymous checks. Never publish prose, state or checkpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pavilion_counts as count
import pavilion_run as run
from pavilion_cases import ARMS,PANELS,NEGATIVE,pin,lines,deck
from plotpoint_view import packet,Lexicon
from plotpoint_report import annotate,challenge,output
from phrasing_report import checked
from foundry_grade import judge


def items(i,a,z,lex):
    for p in PANELS:
        for j in range(48,96):
            b,n=divmod(j,12)
            t=deck()[j]
            d=z["data"][str(b)]
            u=d["cases"][p]
            prompts=lines(t,p)
            kind="quiet"if p in NEGATIVE else"ask"if p=="ask"else"act"
            answer=u["output"]
            prev=[packet(x,n,lex)for x in (d["opening"],*u["prefix"])]
            assert len(prev)==len(prompts)
            msg=packet(answer,n,lex)
            after=packet(u["next"],n,lex)
            record=judge(msg,after,prev,(*t[:-1],{kind:prompts}),kind)
            record["panel"]=p
            def spell(q):
                v=[*lex.ids(t[6][0][q]),3]
                assert len(v)<=5
                return int(answer["lexical"][n][5*q:5*q+len(v)]==v)
            s=[spell(q)for q in range(3)]
            active=kind!="quiet"
            yield dict(seed=i,arm=a,j=j,**record,tool_contact=s[0],holder_contact=s[1],site_contact=s[2],
                       internal=int(all(s)),body=int(answer["solo"][n][0]!=3),
                       leading=int(answer["attempt"][n][0]!=3),speech=int(bool(msg[1])),
                       late=int(u["next"]["attempt"][n][0]!=3),start=int(active and bool(msg[1])),
                       command=answer["choice"][n],route=answer["routes"][n][0],
                       opening=int(bool(prev[0][1])),demo=int(any(bool(y[1])for y in prev[1:])),
                       wrong=int(not active and not record["quiet"]),invalid=int(record["raw"]>0),
                       read=round(answer["read"][n]*1.e6),held=round(answer["hold"][n]*1.e6),
                       first=pin(msg[1][:1]),signals=pin(answer["lexical"][n]),
                       scope=int(record["facts"]and record["need"]and record["use"]and record["effect"]))


def report(h):
    table={k:[]for k in count.FILES}
    for i in (1,2,3):
        if not all((run.place(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(h,i)
        ref,ph=run.old.base(h,i)
        for a in ARMS:
            z,x,y,checksum=checked(run.place(h,i,a))
            cfg=z["cfg"]
            assert cfg["code"]==run.code()and (cfg["seed"],cfg["arm"])==(i,a)
            assert cfg["parent"]==pin(ref)and cfg["phrase"]==pin(ph)and z["scope"][0]==ref["scope"][1]
            before=list(annotate(z["earlier"],i,a,lex,run.LIMIT))
            extra=list(challenge(i,a,z,lex))
            assert len(extra)==576 and all(w["phase"]=="after"for w in extra[288:])
            data=dict(items=list(items(i,a,z,lex)),prior=before,orders=extra[288:])
            for k,g in data.items():table[k].extend(g)
            table["runs"].append(dict(**{k:v for k,v in cfg.items()if k not in ("code","engine")},
                  steps=z["steps"],scripts=pin(cfg["code"]),exam=x["stamp"],repeat=checksum,
                  peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                  exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
                  **{k:pin(g)for k,g in data.items()}))
    table.update(count.total(**table))
    for k,g in table.items():
        for b in range(0,len(g),480):output(f"pavilion_{k}_{b//480+1:03d}.csv",g[b:b+480])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
