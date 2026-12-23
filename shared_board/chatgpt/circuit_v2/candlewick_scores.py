"""CANDLEWICK. Verify prefix probes against the actual sampled stories before grouping."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
import candlewick_trace as trace
from candlewick_totals import ROLES,WHEN,DIRECT,tables,leads
from foreshadow_grade import decode,grade
from foreshadow_restore import w
from foreshadow_cases import report as choices,scene

H=report.DATA.resolve()


def records(tok,i,a):
    folder,lesson,_,dst=trace.kit.paths(Path("."),i)
    author=dst/("author_"+a)
    link=report.read(author/"loaded.json")
    proof=report.read(author/"exam.json")["proof"]
    assert proof==report.read(author/"replay.json")["proof"] and proof["net"]==link["identity"]
    mask=w.read(H/folder/"queries.json")["legal"]
    assert proof["inputs"]==w.digest(H/folder/"queries.json") and proof["source"]==w.digest(H/lesson/"deck.json")
    for tag in trace.examiner.DIRECT:
        form,d,g=tag
        file=trace.examiner.name(tag)
        result=report.read(author/file)
        assert report.FILES[(author/file).as_posix()]==proof["records"][file]
        text={k:list(decode(result[k],tok,mask,192 if k=="story"else 12))for k in ("story",*DIRECT)}
        for u in range(12):
            j=g*12+u
            case=scene(form,j,d)
            asks=[grade.short(text[k][u],case[k])for k in DIRECT]
            sample=text["story"][u]
            yield ((form,d,j),sample["ids"],asks,sample["reason"]=="end",[q[u]for q in result["forecast"]])


def one(t,tok,i,a):
    p=Path("v2candlewick"+a+str(i))
    if not(H/p/"again.json").exists():return
    first=report.read(p/"run.json")
    check=report.read(p/"again.json")
    m=first["proof"]
    assert m==check["proof"] and m["files"]==trace.code()
    assert m["arm"]==a and m["seed"]==i and m["batch"]==4 and len(m["rows"])==72
    author=Path("v2foreshadowreturn"+str(i))/("author_"+a)
    witness=report.read(author/"loaded.json")
    assert witness["identity"]==m["author"] and witness["checked"]==m["exam"]
    assert m["checkpoint"]==report.FILES[(author/"loaded.json").as_posix()]
    summary=dict(seed=i,arm=a)
    t["proofs"].append(dict(**summary,author=m["author"],checkpoint=m["checkpoint"],
          method=w.stamp(m["files"]),groups=w.stamp(m["rows"]),run=report.FILES[(p/"run.json").as_posix()],
          replay=report.FILES[(p/"again.json").as_posix()],elapsed=first["seconds"],second=check["seconds"],
          **m["verification"]))
    items=[]
    for j in range(72):
        name="group%03d"%j
        f=p/(name+".json")
        saved=report.read(f)
        assert len(saved)==4 and report.FILES[f.as_posix()]==m["rows"][name]
        items.extend(saved)
    for n,(r,(key,token,asked,ended,saved))in enumerate(zip(items,records(tok,i,a),strict=True)):
        f,d,j=key
        assert key==(r["form"],r["d"],r["j"]) and saved==r["saved"]
        assert trace.root.signature(token)==r["receipt"] and len(token)==r["pieces"]
        assert trace.positions(tok,token)==(r["marks"],r["actual"])
        sr=dict(**summary,form=f,change=d,j=j)
        t["stories"].append(dict(**sr,digest=r["receipt"],length=len(token),ended=int(ended),
            prompt=r["seen"],source=m["rows"]["group%03d"%(n//4)],onset=w.stamp(r["choices"]),
            kind=r["echo"][-1],prior=saved[-1],**{"at_"+k:r["marks"][k]for k in WHEN}))
        goal=choices(scene(f,j,d))
        compare=choices(scene(f,j,d^1))
        for x,name in enumerate(ROLES):
            orig=r["choices"]["first"][x]
            assert orig["out"]==r["echo"][x]
            pre=dict(**sr,slot=name,truth=goal[x],rival=compare[x],item=goal[1],
                     echo=orig["out"],initial_p=round(orig["confidence"],10),original=saved[x],
                     ask=int(asked[x]),said=r["actual"][name],first_item=r["actual"]["device"],pieces=len(token))
            for k in WHEN:
                at=r["marks"][k]
                z=dict(out=-1,rank=0,confidence=0.,score=0.,loss=0.,lead=0.)
                if at>=0:
                    v=r["choices"][k][x]
                    assert (v["truth"],v["rival"])==(goal[x],compare[x])
                    z={s:float("%.10g"%v[s]) if s not in("out","rank")else v[s]for s in z}
                t["positions"].append(dict(**pre,mark=k,index=at,**z))


def emit():
    assert w.digest(H/"v2books/edition1/alphabet.json")==w.ALPHABET
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    t=defaultdict(list)
    for i in (1,2,3):
        for a in trace.ARMS:one(t,tok,i,a)
    t["panels"]=tables(t["positions"])
    t["leads"]=leads(t["panels"])
    for k,rows in t.items():
        size=4000 if k=="positions"else 600
        for j in range(0,len(rows),size):report.output("candlewick_%s_%02d.csv"%(k,1+j//size),rows[j:j+size])
    print("CANDLEWICK",{k:len(r)for k,r in t.items()})


if __name__=="__main__":emit()
