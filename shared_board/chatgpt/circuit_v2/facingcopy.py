"""FACINGCOPY. Privately mask and inspect the original generated stories.

The local reader observes no arm labels until all ten assignments are rated.
Never include generated text or private ordering files in public results.
"""
import re
from pathlib import Path
import secrets
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chaptermark_run import keep,digest,read,signature

SITES=(("common",1,2),("common",7,1),("far",5,0),("far",10,3))+tuple(("open",j,0)for j in range(6))
ARMS=("original","focus","linked","pooled","shuffled")
DIM=("readable","fidelity","continuity","cause","ending","distinct")
WARN=("contradiction","loop","cut")
CONTRAST={"linked":("pooled","shuffled"),"focus":("original",)}


def folder(h,i):
    assert i in (1,2,3)
    return h/f"v2facingcopy{i}"


def paper(h,i,a):
    assert a in ARMS
    group="chapbook" if a=="focus"else "plotline"
    return h/f"v2{group}return{i}"/("author_"+a)


def pages(h,i,get=read):
    from tokenizers import Tokenizer
    from seafold_verify import decode
    assert not sys.flags.optimize
    base=h/f"v2seafoldcourse{i}"/"queries.json"
    codec=h/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(codec))
    mask=get(base)["legal"]
    checks=dict(seed=i,reader=digest(Path(__file__)),base=digest(base),alphabet=digest(codec),
                sites=SITES,model={},parts={})
    pages=[[]for _ in SITES]
    for a in ARMS:
        path=paper(h,i,a)
        proof=get(path/"replay.json")["proof"]
        assert proof==get(path/"exam.json")["proof"] and proof["seed"]==i and proof["arm"]==a
        assert proof["inputs"]==checks["base"]
        checks["model"][a]=digest(path/"replay.json")
        checks["parts"][a]=[]
        for pos,(p,j,d)in enumerate(SITES):
            name=f"{p}_{d}_0.json"
            sample=get(path/name)
            code=digest(path/name)
            assert code==proof["records"][name]
            record=list(decode(sample["open"],tok,mask,2048)if p=="open"else decode(sample["story"],tok,mask,768))[j]
            checks["parts"][a].append(dict(receipt=code,article=signature(record["text"]),
                   pieces=signature(record["ids"])))
            pages[pos].append(record["text"])
    checks["sites"]=[list(q)for q in SITES]
    return checks,pages


def start(h,i):
    p=folder(h,i)
    checks,_=pages(h,i)
    p.mkdir(exist_ok=True)
    order=p/"order.private"
    if not order.exists():
        assert not list(p.glob("*.json"))
        keep(order,dict(salt=secrets.token_hex(24),slots=[secrets.SystemRandom().sample(ARMS,len(ARMS))for _ in SITES]))
    keep(p/"settings.json",dict(**checks,order=digest(order)))
    print(i,"masked",digest(p/"settings.json"))


def opened(h,i,get=read):
    p=folder(h,i)
    checks,content=pages(h,i,get)
    assert get(p/"settings.json")==dict(**checks,order=digest(p/"order.private"))
    slots=read(p/"order.private")["slots"]
    assert len(slots)==len(SITES)and all(sorted(q)==sorted(ARMS)for q in slots)
    return slots,content


def show(h,i,j):
    assert 1<=j<=len(SITES)
    slots,books=opened(h,i)
    import chapbook_fiction as stories
    f,n,d=SITES[j-1]
    task=stories.OPEN[n]if f=="open"else stories.scenario(f,n,d)[1]
    print("Assignment",j,task)
    for k,label in enumerate(slots[j-1]):
        print("Draft","ABCDE"[k],books[j-1][ARMS.index(label)])


def scores(mark):
    assert re.fullmatch("[012]{6}[01]{3}",mark)
    values=list(map(int,mark))
    return dict(zip(DIM+WARN,values,strict=True),total=sum(values[:len(DIM)]))


def record(h,i,j,marks):
    p=folder(h,i)
    assert not (p/"result.json").exists()and len(marks)==5 and 1<=j<=len(SITES)
    slots,texts=opened(h,i)
    seen={}
    for a,m in zip(slots[j-1],marks,strict=True):
        same=texts[j-1][ARMS.index(a)]
        assert seen.setdefault(same,m)==m,"unequal grades for identical text"
    dest=p/f"marked{j}.json"
    keep(dest,dict(seed=i,sheet=j,setup=digest(p/"settings.json"),marks=[scores(m)for m in marks]))
    print(i,j,digest(dest))


def totals(rows,i):
    assert len(rows)==50 and all(r["seed"]==i for r in rows)
    by={(r["sheet"],r["arm"]):r for r in rows}
    assert len(by)==50
    tables=[]
    tests=[]
    for track,pages,margin,needed in (("scenes",range(1,5),8,3),("open",range(5,11),12,4)):
        z={}
        for a in ARMS:
            same=[by[j,a] for j in pages]
            z[a]=dict(seed=i,track=track,arm=a,**{k:sum(r[k]for r in same)for k in (*DIM,*WARN,"total")})
            assert sum(z[a][k]for k in DIM)==z[a]["total"]
            tables.append(z[a])
        for a,others in (*CONTRAST.items(),("linked",("focus",)),("linked",("original",))):
            wins=sum(all(by[j,a]["total"]>by[j,k]["total"]for k in others)for j in pages)
            least=lambda k:min(z[a][k]-z[b][k]for b in others)
            difference={k:least(k)for k in (*DIM,"total")}
            good=wins>=needed and least("total")>=margin and all(least(k)>=0 for k in DIM)
            if track=="open":good=good and least("cause")>=3
            tests.append(dict(seed=i,track=track,arm=a,baseline="_".join(others),strict=wins,**difference,passed=int(good)))
    return tables,tests


def results(h,i,get=read):
    p=folder(h,i)
    slots,texts=opened(h,i,get)
    config=get(p/"settings.json")
    rows=[]
    for j,(form,n,d)in enumerate(SITES,1):
        path=p/f"marked{j}.json"
        entry=get(path)
        assert entry["seed"]==i and entry["sheet"]==j and entry["setup"]==digest(p/"settings.json")
        for k,(a,grade)in enumerate(zip(slots[j-1],entry["marks"],strict=True)):
            assert scores("".join(str(grade[u])for u in (*DIM,*WARN)))==grade
            body=config["parts"][a][j-1]
            assert signature(texts[j-1][ARMS.index(a)])==body["article"]
            rows.append(dict(seed=i,sheet=j,form=form,j=n,d=d,arm=a,label="ABCDE"[k],
                **grade,**body,marks=digest(path),setup=entry["setup"],parent=config["model"][a]))
    summary,tests=totals(rows,i)
    return dict(rows=rows,summary=summary,decision=tests)


def finish(h,i):
    p=folder(h,i)
    ready=results(h,i)
    keep(p/"result.json",ready)
    print(ready["summary"],ready["decision"])


if __name__=="__main__":
    import os
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and not sys.flags.optimize
    i=int(sys.argv[2])
    mode=sys.argv[3]
    if mode=="start":start(h,i)
    elif mode=="show":show(h,i,int(sys.argv[4]))
    elif mode=="mark":record(h,i,int(sys.argv[4]),sys.argv[5:])
    else:
        assert mode=="finish"
        finish(h,i)
