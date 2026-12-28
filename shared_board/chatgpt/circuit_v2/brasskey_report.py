"""BRASSKEY. Validate both replay orders and score without publishing text or live memory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brasskey_run import place,code,read,sha,pin,c,MODES,PANELS,tasks,syllabus
from paperclip_measure import contact
import brasskey_counts as public
from report import output


def check(h,i):
    d=place(h,i)
    x,y=(read(d/z)for z in ("exam.json","repeat.json"))
    u=x["proof"]
    assert u==y["proof"]and x["stamp"]==y["stamp"]==pin(u)
    cfg=u["identity"]
    assert cfg["seed"]==i and cfg["code"]==code()and cfg["cases"]==syllabus(i)
    lex=c.old.Lexicon(h,i)
    test=c.evaluate(lex)
    assert pin(test)==cfg["test"]
    cards=[];sites=[]
    for a in MODES:
        for v,(p,j,s,y0,b)in zip(u["extra"][a],test,strict=True):
            assert (v["panel"],v["j"],v["line"],v["role"],v["position"])==(p,j,pin(s),y0,b)
            cards.append(dict(seed=i,arm=a,**v))
        for p in PANELS:
            for j,(item,group)in enumerate(zip(tasks(i,p),u["probe"][a][p],strict=True)):
                for k,((name,text,_),r)in enumerate(zip(item["turns"],group,strict=True)):
                    sites.append(dict(seed=i,arm=a,panel=p,j=j,k=k,name=name,cue=pin(text),
                                      **contact(p,item,k,r,lex)))
    row=dict(seed=i,gate=cfg["gate"],receiver=cfg["receiver"],deck=cfg["cases"],test=cfg["test"],
             source=cfg["earlier"],scripts=pin(cfg["code"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
             items=pin(cards),data=pin(sites),ms=round(1000*x["seconds"]),again=round(1000*y["seconds"]))
    return [row],cards,sites


def report(h):
    assert MODES==public.MODES
    table={k:[]for k in public.RAW}
    for i in (1,2,3):
        if not (place(h,i)/"repeat.json").is_file():continue
        for k,v in zip(public.RAW,check(h,i),strict=True):table[k].extend(v)
    table.update(public.total(**table))
    for k,d in table.items():
        for j in range(0,len(d),896):output(f"brasskey_{k}_{j//896+1:03d}.csv",d[j:j+896])
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
