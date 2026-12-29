"""SPEECHMARK. Recover raw command summaries from two verified traversals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import speechmark_run as run
import speechmark_counts as counts
from speechmark_run import ROOT,read,deck,pin,ARMS,setup
from report import output


def collect(h,i):
    d=run.folder(h,i)
    parent,proof=run.reference(h,i)
    conf=run.cfg(proof)
    a,b=(read(d/(k+".json")) for k in ("exam","repeat"))
    assert a==b and a["proof"]["cfg"]==conf and a["stamp"]==pin(a["proof"])
    commands=[];drift=0;ms=back=pieces=padded=0
    lengths=[]
    assert ARMS==counts.ARMS
    for j in range(len(deck.BLOCKS)):
        left,right=(run.verified(d,k,j,conf)for k in ("exam","repeat"))
        z=left["data"]
        assert z==right["data"]and left["stamp"]==a["proof"]["parts"][j]
        assert run.match(parent,proof,j,z["y"])==z["drift"]
        drift=max(drift,z["drift"])
        ms+=left["ms"];back+=right["ms"]
        pieces+=z["pieces"];padded+=z["padded"]
        assert len(z["tokens"])==112 and z["pieces"]==sum(z["tokens"])+3*112
        for k,t in enumerate(deck.prompts(j)):
            for arm in ARMS:
                proposal,gap,lead=z["y"][arm][k]
                commands.append(dict(seed=i,arm=arm,j=j,index=k,text=pin(t),pieces=z["tokens"][k],
                             decision=proposal,gap=gap,lead=lead))
        size=dict(zip(deck.prompts(j),z["tokens"],strict=True))
        for variant in deck.VARY:
            n=[size[text]for (u,r,q),text in deck.cards(j).items()if u==variant]
            lengths.append(dict(seed=i,j=j,variant=variant,n=len(n),total=sum(n),small=min(n),large=max(n)))
    stamp=dict(seed=i,config=pin(conf),parent=conf["parent"],deck=conf["deck"],receipt=a["stamp"],
              commands=pin(commands),drift=drift,ms=ms,repeat_ms=back,pieces=pieces,padded=padded)
    return dict(runs=[stamp],commands=commands,lengths=lengths)


def emit(h):
    setup()
    t={k:[]for k in (*counts.RAW,"lengths")}
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").is_file():continue
        for k,v in collect(h,i).items():t[k].extend(v)
    t.update(counts.total(t))
    for k,g in t.items():
        for j in range(0,len(g),896):output(f"speechmark_{k}_{1+j//896:03d}.csv",g[j:j+896])
        assert g==list(counts.rows(k,"speechmark")),k
    counts.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
