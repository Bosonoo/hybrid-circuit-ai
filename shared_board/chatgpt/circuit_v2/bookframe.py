"""BOOKFRAME. Compare changing the problem with changing the worker.
Public scores retain no prose. Recompute the teaching controls from their seeds.
"""
from pathlib import Path
from difflib import SequenceMatcher
from statistics import median
from collections import defaultdict
from fractions import Fraction
import csv,sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import incharacter_cases as ic
import pilotlight_cases as p
import briar_scenes as world
import briar_prose as prose

START=4693027
RELATIONS=("situation","people","owner")
SOURCES=("model","independent","locked")
PRESENTATIONS=("literal","masked")


def contrasts():
    for origin,other in (("known","items"),("people","both")):
        for ix in range(24):yield "situation",origin,other,ix,ix
    for origin,other in (("known","people"),("items","both")):
        for ix in range(24):yield "people",origin,other,ix,ix
    for panel in p.KINDS:
        for ix in range(0,24,2):yield "owner",panel,panel,ix,ix+1


def specimen(book,panel,ix):
    return book[panel][ix//2][ix%2]


def generator(seed,sample,panel,ix):
    rng=random.Random(seed)
    kid=rng.choice(world.KIDS)
    style=rng.randrange(len(prose.FRAMES))
    r=random.Random(rng.getrandbits(64))
    scene=(world.RESERVED if panel in ("items","both")else world.PRACTICE[::2])[ix//2]
    text,answer=prose.render(r,scene,kid,sample["actor"],style)
    assert text.startswith(kid+" ")and answer in text
    return text


def split(text,trial,masked):
    tokens=ic.words(text)
    if masked:
        own=ic.name(text,trial["write"])
        workers={trial["actor"].lower(),trial["rival"].lower()}
        tokens=["_p"if x in workers else "_c"if x==own else x for x in tokens]
    return tokens


def compare(a,b):
    left,right=sorted((a,b),key=len)
    def spans(v):return list(zip(*(v[k:]for k in range(8))))
    bag=spans(left)
    choices=set(spans(right))
    enough=int(len(left)>=32)
    early=int(enough and a[:32]==b[:32])
    late=int(enough and a[-32:]==b[-32:])
    return dict(first=len(a),second=len(b),full32=enough,early=early,late=late,
                endpoints=early*late,grams=len(bag),hit=sum(x in choices for x in bag),
                longest=SequenceMatcher(None,a,b,autojunk=False).find_longest_match().size)


def control(book,i,source,u,v,l,r):
    seed=START+10007*i+2*l
    return (generator(seed,specimen(book,u,l),u,l),
            generator(seed+int(source=="independent"),specimen(book,v,r),v,r))


def design(i,book,model):
    outcomes=[]
    for kind,u,v,l,r in contrasts():
        a,b=specimen(book,u,l),specimen(book,v,r)
        if kind=="situation":assert a["actor"]==b["actor"]and a["rival"]==b["rival"]
        if kind=="owner":assert a["actor"]==b["rival"]
        for src in SOURCES:
            if src=="model":
                if not model:continue
                left,right=model[u,l],model[v,r]
            else:left,right=control(book,i,src,u,v,l,r)
            for style in PRESENTATIONS:
                masks=style=="masked"
                scores=compare(split(left,a,masks),split(right,b,masks))
                outcomes.append(dict(seed=i,comparison=kind,origin=u,alternate=v,
                    left=l,right=r,source=src,version=style,**scores))
    return outcomes


def read(name):
    for f in sorted((report.HERE/"metrics").glob(name+"_???.csv")):
        with f.open(encoding="utf-8-sig",newline="") as fp:yield from csv.DictReader(fp)


def derive(rows):
    evidence={(int(v["seed"]),v["panel"],2*int(v["j"])+int(v["z"])):v
              for v in read("understory_items") if v["mode"]=="free"}
    grouped=defaultdict(dict)
    out=defaultdict(list)
    for raw in rows:
        row={k:int(x) if str(x).isdigit()else x for k,x in raw.items()}
        i,kind,u,v,src,style=[row[k]for k in ("seed","comparison","origin","alternate","source","version")]
        pair=(row["left"],row["right"])
        key=i,kind,u,v,style,src
        assert pair not in grouped[key]
        m=min(row["first"],row["second"])
        assert 0<=row["hit"]<=row["grams"]==max(m-7,0)
        assert 0<=row["longest"]<=m and row["full32"]==int(m>=32)
        assert row["early"]*row["late"]==row["endpoints"]
        assert row["full32"]>=max(row["early"],row["late"]) and min(row["early"],row["late"])>=0
        assert not(row["early"]or row["late"]) or row["longest"]>=32
        grouped[key][pair]=row
    for key,records in grouped.items():
        i,kind,u,v,style,src=key
        indices=[(l,r)for k,a,b,l,r in contrasts()if (k,a,b)==(kind,u,v)]
        assert list(records)==indices and len(indices)in (12,24)
        values=list(records.values())
        ratio=lambda r:Fraction(r["hit"],r["grams"])if r["grams"] else None
        overlap=[ratio(x)for x in values if x["grams"]]
        labels=dict(seed=i,comparison=kind,origin=u,alternate=v,version=style)
        extra={n:sum(x[n] for x in values)for n in ("early","late","endpoints","full32","hit","grams")}
        if src=="model":
            for side,panel in enumerate((u,v)):
                for name in ("stop","action","event"):
                    extra[f"{name}{side}"]=sum(int(evidence[i,panel,pair[side]][name])for pair in indices)
        med=median(overlap)if overlap else Fraction(0)
        out["summary"].append(dict(**labels,source=src,n=len(indices),eligible=len(overlap),
                median_pct=round(100*float(med),5),span=median(row["longest"] for row in values),**extra))
        if kind=="situation" and src=="model":
            rest=grouped[(*key[:-1],"independent")]
            comparison=[(ratio(records[x]),ratio(rest[x])) for x in indices if records[x]["grams"]]
            wins=sum(a>b for a,b in comparison)
            ties=sum(a==b for a,b in comparison)
            delta=med-median(ratio(x)for x in rest.values())
            out["decision"].append(dict(**labels,n=24,eligible=len(comparison),wins=wins,ties=ties,
                        gain=round(100*float(delta),5),passed=int(wins>=16 and delta>=Fraction(1,10))))
    assert len(grouped)==len(out["decision"])*12 and len(grouped)>0
    return out


def emit(home,out):
    from understory_scores import b,load,sha,both,Tokenizer,u,stamp
    book=p.examples()
    assert p.check(book)==u.p.HISTORIES
    ids=b.encoder(home)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    inputs={k:p.make(book[k],ids)for k in p.KINDS}
    assert p.s.digest(inputs)==u.p.SIGNALS
    rows=[]
    for t in read("understory_runs"):
        i=int(t["seed"])
        folder=out/f"v2understory{i}"
        initial=both(out/f"v2pilotlight{i}")[0]
        proof=both(folder)[0]
        assert initial["scripts"]==u.p.code()and stamp(initial)==proof["pilot"]
        assert proof["scripts"]==u.scripts()and t["writer"]==proof["ref"]["whole"]
        for s in ("exam","repeat","tapes"):assert t[s]==sha(folder/(s+".json"))
        traces=load(folder/"tapes.json")
        rec=u.measure(traces,inputs,tok,initial["decisions"])
        assert rec==proof["rows"]
        assert [dict(seed=str(i),**{k:str(v)for k,v in row.items()})for row in rec]==[
            v for v in read("understory_items")if v["seed"]==str(i)]
        model={(k,j*2+z):u.decode(tok,u.content(row)[0])for k in p.KINDS for z in range(2)
               for j,row in enumerate(traces[k][str(z)]["free"]["ids"])}
        assert len(model)==96
        rows.extend(design(i,book,model))
    result=derive(rows)
    result["pairs"]=rows
    for name,table in result.items():
        for j in range(0,len(table),432):
            report.output(f"bookframe_{name}_{1+j//432:03d}.csv",table[j:j+432])
    print("BOOKFRAME",len(rows),"comparisons including both renderings")


def test():
    rows=list(read("bookframe_pairs"))
    scores=derive(rows)
    for name,v in scores.items():
        official=list(read("bookframe_"+name))
        assert len(v)==len(official)
        for a,b in zip(v,official,strict=True):
            assert {k:str(y)for k,y in a.items()}=={k:y for k,y in b.items()if y!=""}
    book=p.examples()
    assert 1<=len({v["seed"] for v in rows})<=3
    for i in sorted({int(v["seed"])for v in rows}):
        expected=design(i,book,None)
        assert [{k:str(v)for k,v in row.items()}for row in expected]==[
            r for r in rows if int(r["seed"])==i and r["source"]!="model"]
    print("BOOKFRAME",len(rows),"comparisons and generator controls verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    elif sys.argv[1:]==["check"]:
        q=compare(["a"]*33,["a"]*35)
        assert q["hit"]==q["grams"]==26 and q["longest"]==33 and q["endpoints"]
        assert compare([],[])["grams"]==0 and compare(["a"]*7,["a"]*7)["full32"]==0
        assert compare(["a"]*32,["b"]*32)["longest"]==0
        print("BOOKFRAME duplicate, short and nonmatching controls verified")
    else:assert len(sys.argv)==3;emit(*map(Path,sys.argv[1:]))
