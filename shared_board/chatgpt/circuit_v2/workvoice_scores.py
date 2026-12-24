"""WORKVOICE. Tabulate the frozen role intervention. No draft text is exported."""
import sys,json
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workvoice_run as r
from workvoice_run import w,y,cases
import foreshadow_grade as library
import incharacter_cases as c
from broadsheet_scores import words,check,performance,Tokenizer
from homeport_scores import report,hashed,H
from test_workvoice_public import grade


def delta(a,b):
    if a==b:return -1
    return next((j for j,(x,y)in enumerate(zip(a,b))if x!=y),min(len(a),len(b)))


def measure(v,tok,task,reference,prior,practice):
    z=task["original"]
    a=v["ids"]
    text=words(tok,a)
    seq=c.words(text)
    tests=check(tok,a,"story",task,"","")
    h=c.story(z,dict(reason="end"if a[-1]==3 else"limit",ids=a,text=text,blocked=v["veto"]))
    title=c.name(text,z["setup"]+" "+z["ask"][0])
    other=c.name(words(tok,reference["ids"]),z["setup"]+" "+z["ask"][0])
    action=int(any(u[2]==1 for u in library.occurrences(text,z["tool"])))
    lines=library.grade.sentences(text)
    return dict(pieces=len(a),ended=tests["ended"],veto=v["veto"],role=h["role"],
            have=int(z["job"]in seq),rival=int(z["rival"]in seq),
            opposite=int(z["rival"]in seq and z["job"]not in seq),
            tool=h["tool"],signal=h["signal"],shape=h["structure"],name=int(bool(title)),
            same=int(bool(title)and title==other),action=action,event=tests["right"],
            first_change=delta(reference["ids"],a),job_change=delta(prior["ids"],a),
            full=w.stamp(text),steps=w.stamp(a),sentences=len(lines),reuse=sum(x in practice[1]for x in lines),
            **{k:v[k]for k in ("first","begin","last","rest","history")},pulse=v["role"])


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not(H/p/"replay.json").is_file():continue
        x,z=[report.read(p/(k+".json"))for k in ("exam","replay")]
        src=y.site(Path(),i)/"pair"
        parent=report.read(src/"replay.json")["proof"]
        assert parent==report.read(src/"exam.json")["proof"]and parent["scripts"]==y.scripts()
        proof=x["proof"]
        assert proof==z["proof"]and proof["seed"]==i and proof["scripts"]==r.scripts()
        assert proof["source"]==hashed(src/"replay.json")and proof["policy"]==parent["policy"]
        assert proof["atlas"]==parent["atlas"]
        deck=Path(f"v2foreshadow{i}/deck.json")
        libraryref=report.read(deck)["stories"]
        practice=library.views(i,libraryref)
        t["runs"].append(dict(seed=i,policy=proof["policy"],atlas=proof["atlas"],source=proof["source"],
                        scripts=w.stamp(proof["scripts"]),exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),
                        library=libraryref,deck=hashed(deck),seconds=x["seconds"],again=z["seconds"]))
        for panel in cases.PANELS:
            for j,task in enumerate(cases.cases(panel)):
                k=panel+"_%02d"%j
                mark=dict(seed=i,panel=panel,case=j)
                a,b=[q/(k+".json")for q in (src,p)]
                prev,v=report.read(a),report.read(b)
                assert hashed(a)==parent["cases"][k]and hashed(b)==proof["cases"][k]
                assert prev["layout"]==w.stamp(task)
                pre=prev["visits"][:3]
                actual=performance(tok,task,dict(through=pre,held=0),{})
                ok=v["available"]
                for u,checkpoint in enumerate(v["checkpoints"]):
                    assert checkpoint["file"]==w.digest(H/p/(k+"_"+str(u)+".npz"))
                    assert checkpoint["actual"]==w.stamp(pre[u])
                    t["saves"].append(dict(**mark,j=u,**checkpoint))
                assert len(pre)==len(v["checkpoints"])+ok
                for u,prompt in enumerate(v["probes"]):
                    result=check(tok,prompt["ids"],"job",task,"","")
                    good=result["right"]*prompt["actual"]*int(not prompt["veto"])
                    t["queries"].append(dict(**mark,j=u,voluntary=prompt["active"]*good,possible=good,
                        total=len(prompt["ids"]),ended=result["ended"],out=result["out"],
                        **{k:q for k,q in prompt.items()if k!="ids"}))
                for u,read in enumerate(v["posts"]+([v["heard"]]if ok else [])):
                    assert u==read["post"]
                    for prop,out in read["read"].items():
                        t["roles"].append(dict(**mark,j=u,property=prop,**out,
                                **{a:read[a]for a in ("pulse","matrix","mass","update")}))
                t["items"].append(dict(**mark,available=ok,actual=hashed(a),receipt=hashed(b),
                           job=actual[0]["passed"],event=actual[2]["passed"]if ok else 0,
                           greeting=actual[1]["passed"]if len(actual)>1 else 0,
                           open=v.get("deliberated",0),submitted=v.get("submitted",0),
                           matched=v.get("matched",0),earlier=len(v["checkpoints"])))
                if not ok:continue
                drafts=v["drafts"]
                if v["deliberated"]:
                    assert drafts["off"]["ids"][:v["matched"]]==pre[2]["issued"]
                    if v["submitted"]:
                        assert drafts["off"]["ids"]==pre[2]["issued"]
                        assert words(tok,drafts["off"]["ids"])==pre[2]["sent"]
                for mode,u in drafts.items():
                    t["drafts"].append(dict(**mark,mode=mode,
                        **measure(u,tok,task,drafts["off"],drafts["first"],practice)))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),850):
            report.output("workvoice_%s_%03d.csv"%(k,j//850+1),rows[j:j+850])
    print("WORKVOICE",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
