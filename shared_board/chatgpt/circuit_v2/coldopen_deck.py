"""COLDOPEN. Supply an independent reader only anonymous disjoint story fragments."""
from pathlib import Path
import sys,json,re,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpage_data import (first,second,third,fourth,course,depth,contrast,repeat,
    samples,verified,play,Lexicon,sha,pin)
from playroom_world import SET
STUDY=("direct","reword","other")
GROUPS={"first":("compose","mixed","aligned","three","twelve"),
        "contrast":("entry","through"),"repeat":("last","full")}
GOALS=tuple(v.goal for pair in SET.values()for v in pair)
assert len(set(GOALS))==24


def key(q):
    k=1+4*q["pair"]+q["goal"]
    assert GOALS[k-1]==q["aim"]
    return k


def split(text):
    sentences=re.findall(r"[^.!?]*[.!?]+|[^.!?]+$",text)
    assert "".join(sentences)==text
    return tuple("".join(g).strip()for g in (sentences[:2],sentences[2:]))


def series(home,i,group):
    lex=Lexicon(home,i)
    def get(task,mark,tag):
        return samples(home,i,task,tag,verified(mark,tag),lex)
    if group=="first":
        data=get(first,course,"playroom")
        more=get(second,depth,"longkeel")
        assert data["aligned"]==more.pop("aligned")
        data.update(more)
    elif group=="contrast":data=get(third,contrast,"crossdraft")
    elif group=="repeat":data=get(fourth,repeat,"repertoryfinal")
    else:raise ValueError(group)
    for a in GROUPS[group]:
        t=data[a]
        for p in STUDY:
            deck=play(p)
            for j,q in enumerate(deck):
                r=t["cases"][p][j]
                x,y=split(r["reply"])
                assert q["j"]==j and key(q)!=key(deck[j^1])
                info=dict(seed=i,bundle=group,arm=a,panel=p,j=j,aim=key(q),alternative=key(deck[j^1]),
                      present=int(bool(x)),long=int(bool(y)),entered=r["ready"],ended=r["ended"],
                      follow=r["follow"],fields=r["mentions"],prior=int(r["mark"]=="11111"),
                      purpose=int(r["mark"][1]),complete=r["complete"],raw=r["raw"],exam=t["digest"],
                      request=pin(q),answer=pin(r["pieces"]),prose=pin(r["reply"]))
                yield info,x,y


def deck(home,i,group):
    trial=list(series(home,i,group))
    assert len(trial)==len(GROUPS[group])*72
    unique=sorted({x for r,*pair in trial for x in pair if x},key=lambda x:pin(["coldopen",group,i,x]))
    cards=[dict(id=n,text=x)for n,x in enumerate(unique,1)]
    assert len({pin(x)for x in unique})==len(unique)
    index={c["text"]:c["id"]for c in cards}
    index[""]=0
    rows=[dict(r,start=index[x],continuation=index[y],head=pin(x),tail=pin(y))for r,x,y in trial]
    assert all((r["start"]!=0)==bool(r["present"])and (r["continuation"]!=0)==bool(r["long"])for r in rows)
    return cards,rows


def private(home,i,group):
    assert home==home.resolve()and home.is_dir()and i in (1,2,3)and group in GROUPS
    directory=home/"v2coldopen28"
    assert directory.resolve()==directory
    return directory/(group+str(i)+".jsonl")


def verify(home,i,group,new=False):
    begin=time.monotonic()
    dest=private(home,i,group)
    cards,rows=deck(home,i,group)
    content="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"for r in cards).encode()
    if new and not dest.exists():
        assert shutil.disk_usage(home).free>=17*2**30+len(content)
        dest.parent.mkdir(exist_ok=True)
        assert len(content)+sum(p.stat().st_size for p in dest.parent.glob("*"))<=256*2**20
        with dest.open("xb")as out:out.write(content)
    assert time.monotonic()-begin<1200 and dest.read_bytes()==content
    print("COLDOPEN",group,i,len(cards),len(rows),sha(dest),pin(rows),round(time.monotonic()-begin,2))
    return cards,rows,sha(dest)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert split("Hello! Hi... How? Really")==("Hello! Hi...","How? Really")
    assert split("One short line")==("One short line","")
    assert split("")==("","")
    verify(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],True)
