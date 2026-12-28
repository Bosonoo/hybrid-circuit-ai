"""COUNTERPAGE. Only digests, indices and aggregate comparisons in the public data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_grade as course
import longkeel_grade as depth
import playroom_read as first
import longkeel_read as second
import crossdraft_grade as contrast
import crossdraft_read as third
import repertory_final_grade as repeat
import repertory_final as fourth
from playroom_report import examine,packet,Lexicon,read,sha,pin,output,play,PANELS
from playroom_grade import BITS,rows
FIELDS=("same","spoken","equal_text","bind","addressed","credible","complete","intrusion",
        "follow","match","both_end","invalid","primary","secondary")


def verified(study,name):
    result=study.grade()
    for k,v in result.items():assert v==list(rows(k,name)),k
    return {(r["seed"],r["arm"],r["panel"],r["j"]):r for r in result["judgments"]if r["family"]=="study"}


def samples(home,i,run,name,grades,lex):
    trials={}
    reports={r["arm"]:r for r in rows("runs",name)if r["seed"]==i}
    logs=[r for r in rows("stories",name)if r["seed"]==i]
    pack,=[r for r in rows("packs",name)if r["seed"]==i]
    assert pin(logs)==pack["source"]
    for a in run.ALL:
        module=first if a in first.ALL else second if a in second.ALL else run
        d=module.place(home,i,a)
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)==reports[a]["exam"]
        assert sha(d/"repeat.json")==reports[a]["repeat"]and z["code"]==module.code()
        assert (z["seed"],z["arm"])==(i,a)
        measured=list(examine(i,a,z,lex,{}))
        actual=[r for r in logs if r["arm"]==a]
        assert measured==[{k:v for k,v in row.items()if k!="card"}for row in actual]
        records={(r["panel"],r["j"]):r for r in actual if r["family"]=="study"}
        details={}
        for p in PANELS:
            group=[]
            for j,q in enumerate(play(p)):
                k,lane=divmod(j,12)
                before=z["trials"]["main"+str(k)]
                entry=packet(before["entry"],lane,lex)
                turns=before["answers"][p]
                answer=packet(turns["response"],lane,lex)
                later=packet(turns["later"],lane,lex)
                row=records[p,j]
                assert pin(answer[1])==row["response"]and pin(later[1])==row["later_reply"]
                assert row["origin"]==before["anchor"]and row["prompt"]==pin(q)
                if row["story"]:
                    audit=grades[i,a,p,j]
                    assert audit["card"]==row["card"]
                    mark="".join(str(audit[t])for t in BITS)
                    passed=audit["complete"]
                    assert passed==int(mark=="11111")*row["eligible"]
                else:
                    assert p=="cancel"
                    mark=""
                    passed=row["eligible"]
                group.append(dict(ready=row["ready"],opening=entry[0],reply=answer[0],later=later[0],
                    ended=row["ended"],raw=row["raw"],follow=row["follow"],mentions=row["mentions"],
                    mark=mark,complete=passed,reuse=row["reuse"],old=row["legacy"],pieces=answer[1]))
            details[p]=group
        trials[a]=dict(cases=details,digest=pin(z))
    return trials


def differences(i,a,cases):
    result=[]
    for p,group in cases.items():
        assert len(group)==24
        for j in range(0,len(group),2):
            u,v=group[j:j+2]
            assert u["opening"]==v["opening"]
            x,y=u["pieces"],v["pieces"]
            k=next((n for n,(c,d)in enumerate(zip(x,y))if c!=d),min(len(x),len(y)))
            both=u["complete"]*v["complete"]
            pair=dict(seed=i,arm=a,panel=p,j=j//2,prefix=k,left=len(x),right=len(y),
                same=int(x==y),spoken=int(bool(x and y)),equal_text=int(u["reply"]==v["reply"]),
                bind=u["mentions"]*v["mentions"],addressed=int(bool(u["mark"]and u["mark"][1]==v["mark"][1]=="1")),
                credible=int(u["mark"]==v["mark"]=="11111"),complete=both,
                intrusion=int(not(u["ready"]and v["ready"])),follow=u["follow"]*v["follow"],
                match=u["reuse"]*v["reuse"],both_end=u["ended"]*v["ended"],invalid=int(u["raw"]+v["raw"]>0),
                primary=u["complete"],secondary=v["complete"],x=pin(x),y=pin(y))
            assert pair["same"]==int(pair["x"]==pair["y"])
            result.append(pair)
    return result


def material(h,ids):
    assert ids and ids==tuple(range(1,len(ids)+1))and set(ids)<=set(course.RATINGS)
    assert h.is_dir()and h==h.resolve()
    views={}
    pairs=[]
    summary=[]
    main=verified(course,"playroom")
    larger=verified(depth,"longkeel")if any(i in depth.RATINGS for i in ids)else None
    more=verified(contrast,"crossdraft")if any(i in contrast.RATINGS for i in ids)else None
    again=verified(repeat,"repertoryfinal")if any(i in repeat.RATINGS for i in ids)else None
    for i in ids:
        lex=Lexicon(h,i)
        v=samples(h,i,first,"playroom",main,lex)
        if i in depth.RATINGS:
            test=samples(h,i,second,"longkeel",larger,lex)
            assert v["aligned"]==test.pop("aligned")
            v.update(test)
        for marks,model,source,ratings in ((contrast,third,"crossdraft",more),(repeat,fourth,"repertoryfinal",again)):
            if i in marks.RATINGS:
                test=samples(h,i,model,source,ratings,lex)
                for a,detail in test.items():
                    if a in v:assert v[a]==detail
                    else:v[a]=detail
        for a,trial in v.items():
            for k,records in trial["cases"].items():
                g=differences(i,a,{k:records})
                pairs.extend(g)
                stats={t:sum(r[t]for r in g)for t in FIELDS}
                summary.append(dict(seed=i,arm=a,panel=k,n=len(g),**stats,exam=trial["digest"]))
                for r in records:r["length"]=len(r.pop("pieces"))
        views[i]=v
    return dict(world={p:play(p)for p in PANELS},starts=views),dict(pairs=pairs,summary=summary)


def run(h,ids):
    # Keep earlier starts in the table whenever public records are extended.
    assert sorted(course.RATINGS)==list(ids)
    _,tables=material(h,ids)
    for k,records in tables.items():
        for t in range(0,len(records),480):output(f"counterpage_{k}_{1+t//480:03d}.csv",records[t:t+480])
        assert records==list(rows(k,"counterpage"))
    for r in tables["summary"]:
        if r["panel"]in ("direct","other"):
            print(*[r[k]for k in ("seed","arm","panel","same","bind","addressed","credible","complete")])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),tuple(map(int,sys.argv[2:])))
