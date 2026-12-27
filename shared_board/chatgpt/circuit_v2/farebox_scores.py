"""Paired scores from the frozen FAREBOX exams. No decoded text is exported."""
from pathlib import Path
import csv,sys
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farebox as f
from onward import parse
from onward_scores import same,sha,mark,code,stamp,table
import report

def zeros(r):return r["choice"]==r["key"]


def summary(rows,tag):
    listed=defaultdict(list)
    for v in rows:listed[v["name"]].append(v)
    assert set(listed)==set(f.FORMS)
    deck=f.w.c.labels("decay")[2]
    out=defaultdict(list)
    for n in f.FORMS:
        q=listed[n]
        assert len(q)==114
        for j,v in enumerate(q):
            assert (v["j"],v["key"])==(j,deck[j])
            assert -3<=v["choice"]<23 and -1<=v["first"]<23
            assert v["ended"] in (0,1) and v["raw"] in (0,1)
            assert v["choice"]<0 or (v["first"]==v["choice"] and v["ended"])
            assert v["size"]>0 and len(mark(v["token"]))==len(mark(v["receipt"]))
        t=Counter(v["token"]for v in q)
        out["scores"].append(dict(**tag,name=n,n=114,low=min(v["size"]for v in q),
            high=max(v["size"]for v in q),correct=sum(zeros(v)for v in q),
            initial=sum(v["first"]==v["key"]for v in q),
            raw=sum(v["raw"]for v in q),ended=sum(v["ended"]for v in q),
            station=sum(v["first"]>=0 for v in q),initial_i=sum(v["first"]==8 for v in q),
            initial_i_wrong=sum(v["first"]==8 and v["key"]!=8 for v in q),
            valid=sum(v["choice"]>=0 for v in q),ties=sum(v["choice"]==-3 for v in q),
            premature=sum(v["choice"]==-2 for v in q),distinct=len(t),largest=max(t.values())))
    def compare(x,y,letter=-1):
        seq=list(zip(listed[x],listed[y],strict=True))
        fixed=sum(zeros(b)and not zeros(a)for a,b in seq)
        lost=sum(zeros(a)and not zeros(b)for a,b in seq)
        shift=sum(a["first"]==8 and b["first"]==letter for a,b in seq)if letter>=0 else 0
        out["paired"].append(dict(**tag,source=x,target=y,same_length=sum(a["size"]==b["size"]for a,b in seq),
            keep=sum(zeros(a)and zeros(b)for a,b in seq),repair=fixed,spoil=lost,net=fixed-lost,
            changed=sum(a["token"]!=b["token"]for a,b in seq),
            left_i=sum(a["first"]==8 and b["first"]!=8 for a,b in seq),
            shift=shift,advantage=int(fixed-lost>=23),copy=int(shift>=57)))
        return out["paired"][-1]
    location=[]
    for n in ("1","2","4","8"):
        effect=compare("back"+n,"front"+n)
        assert effect["same_length"]==114
        location.append(effect)
    for a in ("ask","start","go"):
        for b in ("we","they"):
            assert compare(a+"_i",a+"_"+b)["same_length"]==114
    for a in ("our","all"):
        compare("other",a)
    compare("everyday","plural")
    compare("destination","plural2")
    for j in range(3):
        for digits in f.product("iw",repeat=3):
            if digits[j]=="w":continue
            x="p"+"".join(digits)
            v=compare(x,x[:j+1]+"w"+x[j+2:])
            assert v["same_length"]==114
            if x=="piii" and j==0:pronoun=v
    for x,y in (("last_end","last_first"),("destination_last","destination_first"),
                ("board","board_ask"),("board_ask","board_end"),
                ("everyday","piii"),("piii","front4"),("piii","back4")):
        compare(x,y)
    swaps=[compare("everyday","swap"+s,f.w.c.LETTERS.index(s))for s in "KMRT"]
    assert all(s["same_length"]==114 for s in swaps)
    out["call"].append(dict(**tag,location_net=location[2]["net"],location=location[2]["advantage"],
                pronoun_net=pronoun["net"],pronoun=pronoun["advantage"],
                copy_low=min(s["shift"]for s in swaps),copy=int(all(s["copy"]for s in swaps))))
    return out


def private(work,i,a):
    source=work/f"v2wayfarer{i}"
    d,=[q for q in (source/a,*source.glob("leased_"+a+"_*"))if(q/"return.json").is_file()]
    x,old,past=same(d)
    code(x["scripts"])
    q,ex,rp=same(work/f"v2farebox{i}"/a)
    cfg=q["run"]
    alpha=q["letters"]
    assert len(set(alpha))==len(alpha)==23 and alpha[8]==48
    assert q["ticks"]>0 and cfg["data"]==f.DECK and cfg["forms"]==f.SOURCE
    assert cfg["writer"]==x["ref"]["whole"] and cfg["seed"]==i and cfg["arm"]==a
    assert cfg["code"]==sha(Path(f.__file__))and cfg["parent"]==old and cfg["replay"]==past
    assert set(q["answers"])==set(q["lengths"])==set(f.FORMS)
    for name,k in zip(f.REF,("0","6","7","8"),strict=True):
        assert q["answers"][name]==x["panels"][k]["reply"]
    tag=dict(seed=i,arm=a)
    meta=dict(**cfg,ticks=q["ticks"],exam=ex,repeat=rp,results=stamp(q))
    deck=f.w.c.labels("decay")[2]
    rows=[]
    for n in f.FORMS:
        inputs=zip(q["answers"][n],q["lengths"][n],deck,strict=True)
        for j,(ans,size,v)in enumerate(inputs):
            raw,rt,z,zt,b,bt=ans
            assert min(raw,z,b)>=0 and all(bit in(0,1)for bit in(rt,zt,bt))
            rows.append(dict(**tag,name=n,j=j,key=v,size=size,choice=parse(ans,alpha),
                    first=alpha.index(z)if z in alpha and not zt else -1,
                    raw=int(raw==alpha[v]and not rt),ended=int(b==3 and not bt),
                    token=stamp(z),receipt=stamp(ans)))
    return tag,meta,rows


def emit(out):
    data=defaultdict(list)
    for i in (1,2,3):
        for a in ("combined","anchor"):
            if not(out/f"v2farebox{i}"/a/"repeat.json").is_file():continue
            tag,check,rows=private(out,i,a)
            data["sources"].append(check)
            data["items"].extend(rows)
            for k,v in summary(rows,tag).items():data[k].extend(v)
    assert data
    for key,rows in data.items():
        for j in range(0,len(rows),500):
            report.output(f"farebox_{key}_{j//500+1:03d}.csv",rows[j:j+500])


def read(name):
    for path in sorted((Path(__file__).parent/"metrics").glob("farebox_"+name+"_???.csv")):
        with path.open(encoding="utf-8")as file:
            for row in csv.DictReader(file):
                yield {k:int(v) if len(v)<18 and v.lstrip("-").isdigit()else v for k,v in row.items()}


def public():
    sets=list(read("sources"))
    items=list(read("items"))
    group=lambda v:(v["seed"],v["arm"])
    parent={group(r):r for r in table("checks")if r["part"]==0}
    writers={group(r):r for r in table("writers")}
    original={(group(q),q["form"],q["j"]):q["reply"]for q in table("responses")}
    summary_rows=defaultdict(list)
    assert len(sets)==len({group(r)for r in sets})>0
    assert len(items)==len(sets)*50*114
    for check in sets:
        key=group(check)
        assert check["forms"]==f.SOURCE and check["data"]==f.DECK and check["code"]==sha(Path(f.__file__))
        assert check["writer"]==writers[key]["whole"]
        assert check["parent"]==parent[key]["exam"] and check["replay"]==parent[key]["repeat"]
        rows=[r for r in items if group(r)==key]
        for r in rows:
            if r["name"]in f.REF:
                idx=[0,6,7,8][list(f.REF).index(r["name"])]
                assert r["receipt"]==original[key,idx,r["j"]]
        result=summary(rows,dict(seed=key[0],arm=key[1]))
        print(*key,result["call"][0])
        for k,v in result.items():summary_rows[k].extend(v)
    for k,v in summary_rows.items():assert v==list(read(k))
    print("FAREBOX checked",len(items),"replies")


def fixture():
    rows=[]
    keys=f.w.c.labels("decay")[2]
    for n in f.FORMS:
        for j,v in enumerate(keys):
            i=(v+1)%23 if n in ("back4","piii")and j<23 else v
            if n=="everyday"and j<57:i=8
            if n.startswith("swap")and j<57:i=f.w.c.LETTERS.index(n[-1])
            rows.append(dict(name=n,j=j,key=v,size=18,choice=i,first=i,raw=int(i==v),ended=1,
                             token=stamp(i),receipt=stamp(j)))
    q=summary(rows,{})["call"][0]
    assert q==dict(location_net=23,location=1,pronoun_net=23,pronoun=1,copy_low=57,copy=1)
    print("FAREBOX length controls, repairs and substitution checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:fixture()
    elif sys.argv[1:]==["test"]:public()
    else:
        assert len(sys.argv)==2
        emit(Path(sys.argv[1]))
