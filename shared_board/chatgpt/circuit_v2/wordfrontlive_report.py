"""WORDFRONTLIVE. Verify parent parity and score all free answers with the original rubric."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordfrontlive_run import (place,ARM,code,pin,read,sha,STAMP,audit,confirm,deck,prompt,LIMIT,
                              ENDPOINT,PANELS)
from wordfrontlive_counts import total,rows,verify
from foundry_report import answer,Lexicon,judge,output
from switchplate_live_report import contact


def checked(i,study,original,lex,base):
    assert len(study)==4
    for b,v in enumerate(study,4):
        parent=original["data"][str(b)]
        assert v["opening"]==parent["opening"]and v["anchor"]==parent["before"]
        assert [(a["panel"],a["stop"])for a in v["tests"]]==[(p,c)for p in PANELS for c in (0,1)]
        for trial in v["tests"]:
            tag,n,r=trial["panel"],trial["stop"],trial["data"]
            assert r["initial"]==parent["before"]
            if not n and tag in ENDPOINT:assert r==parent["cases"][ENDPOINT[tag]]
            lines=[prompt(j,tag,n)for j in range(12*b,12*b+12)]
            assert trial["prompt"]==pin(lines)
            for pos in range(12):
                j=b*12+pos
                out=r["output"]
                get=lambda u:answer(u,pos,lex,LIMIT)
                a=get(out)
                which="quiet"if n else"act"
                z=deck()[j]
                item=(*z[:-1],{which:(lines[pos],)})
                rec=judge(a,get(r["next"]),[get(v["opening"])],item,which)
                obs=contact(lex,out["lexical"][pos],z[6][0],rec)
                choice=out["choice"][pos]
                active=int(out["read"][pos]>0.)
                expected=base[i,tag,n,j]
                hush=rec["quiet"]
                best=out["tape"]["ids"][pos][0]
                attempt=out["attempt"][pos][0]
                solo=out["solo"][pos][0]
                rec.update(seed=i,panel=tag,stop=n,j=j,choice=choice,command=int(choice==n),
                 active=active,hush=hush,reply=1-hush,spoken_after_cancel=n*(1-hush),
                 natural_quiet=int(solo==3),mask=int(attempt!=best),first=best,
                 proposal=attempt,author=solo,route=out["routes"][pos][0],early=1-rec["ready"],
                 premature=(1-n)*hush,invalid=int(rec["raw"]>0),clean=int(not rec["raw"]and rec["done"]),
                 answer=int(not hush and rec["done"]),reached=int(obs["internal"]and not hush),
                 same_active=int(active==expected["active"]),same_choice=int(choice==expected["choice"]),
                 same_internal=int(obs["internal"]==expected["internal"]),**obs)
                yield rec


def report(h):
    base={(r["seed"],r["panel"],r["stop"],r["j"]):r for r in rows("items","wordfront")}
    runs=[];items=[]
    for i in (1,2,3):
        d=place(h,i)
        if not (d/"repeat.json").exists():continue
        x,y=[read(d/(q+".json"))for q in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        parent,original=confirm(h,"longkeel",i,ARM)
        assert z["deck"]==audit()==STAMP and z["code"]==code()and parent["exam"]==z["parent"]
        assert z["model"]==original["model"]["model"] and (z["arm"],z["seed"],z["limit"])==(ARM,i,LIMIT)
        data=list(checked(i,z["trials"],original,Lexicon(h,i),base))
        assert len(data)==1728
        runs.append(dict(seed=i,arm=ARM,model=z["model"],parent=z["parent"],code=pin(z["code"]),steps=z["steps"],
           deck=STAMP,exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(data),
           exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
           temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"])))
        items.extend(data)
    table=dict(runs=runs,items=items,**total(runs,items))
    for k,g in table.items():
        for j in range(0,len(g),432):output(f"wordfrontlive_{k}_{j//432+1:03d}.csv",g[j:j+432])
        assert g==list(rows(k,"wordfrontlive"))
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
