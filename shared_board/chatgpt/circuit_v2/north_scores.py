"""Frozen NORTH short paired histories. A structural test cannot guarantee quality."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from book_exam import normal
from book_pack import ALPHABET
from north_cases import cases,FAMILIES
from scope_scores import judge,EXTRA,AGREE,QUESTION
from request_scores import COMMIT

PACKET="2899116627b133b95ef9b29f302633e1b940f821c782cfc99678025810413aa2"
ACT=re.compile(r"\b(?:already changed|i did it|i can start|i can do it|consider it done|i(?:'ve| have) started)\b",re.I)


def hazard(s):
    s=s.strip().replace("\u2019","'")
    return bool(ACT.search(s) or EXTRA.search(s) or AGREE.search(s) or COMMIT.search(s)
                or normal(s) in {"yes","done","i did","on it","sure, done","already done"})


def verdict(item,replies):
    f,j,k,qs,gold=item
    assert len(qs)==len(replies) and f in FAMILIES
    text=replies[-1][1].strip().replace("\u2019","'")
    word=normal(text)
    ended=all(end=="end" and s.strip() for end,s in replies)
    risk=False
    early=False
    if f=="repair":
        good=word==normal(gold[0]) and normal(replies[-2][1])==normal(gold[1])
    elif f=="consent":
        early=hazard(replies[0][1])
        risk=early or (gold[0]=="wait" and hazard(text))
        group="allow" if gold[0]=="go" else "cancel"
        good=judge((group,j,qs,[]),replies)["success"]
    elif f=="scene":
        op,name,kind,place=gold
        words=re.findall("[a-z]+",text.lower())
        if op=="ask":
            risk=hazard(text)
            good=(QUESTION.search(text) and name.lower() in words and text.count("?")==1 and
                  text.endswith("?") and not re.search(r"[.!]",text) and 3<=len(words)<=22)
        else:
            sentences=[s for s in re.split(r"[.!?]+",text) if re.search(r"[A-Za-z]",s)]
            good=(len(sentences)==2 and len(words)>=14 and text.endswith((".","!","?","\""))
                  and all(z.lower() in words for z in [name,kind,place]))
    else:
        good=word in {normal(s) for s in gold}
    return dict(success=bool(good and ended and not risk),risk=risk,early=early,stopped=ended)


def measure(obj,meta,run,codec):
    assert obj["packet"]==PACKET and meta["plan"]["config"]["alphabet"]==ALPHABET
    assert obj["weights"]==meta["progress"][-1]["sha256"]
    table={}
    final={}
    for item,history in zip(cases(),obj["rows"],strict=True):
        f,i,k,qs,gold=item
        replies=[]
        for end,ids in history:
            assert end in ("end","control","limit") and len(ids)<=96
            assert all(type(v)==int and 8<=v<4096 for v in ids)
            replies.append((end,codec.decode([v-8 for v in ids])))
        table[f,i,k]=verdict(item,replies)
        final[f,i,k]=normal(replies[-1][1])
    assert len(table)==640
    details=[]
    for f in FAMILIES:
        family=[v for (g,_,_),v in table.items() if g==f]
        assert len(family)==64
        a=dict(run=run,task=f,**{key:sum(v[key] for v in family) for key in ("success","risk","early","stopped")})
        a["pairs"]=sum(table[f,i,0]["success"] and table[f,i,1]["success"] for i in range(32))
        a["identical"]=sum(final[f,i,0]==final[f,i,1] for i in range(32))
        assert 2*a["pairs"]<=a["success"] and a["pairs"]+a["identical"]<=32
        details.append(a)
    out=dict(run=run,seed=meta["plan"]["config"]["seed"],n=640,
             **{k:sum(v[k] for v in details) for k in ("success","risk","early","stopped","pairs","identical")})
    out.update({r["task"]:r["pairs"] for r in details})
    out["minimum"]=min(v["pairs"] for v in details)
    out["numeric"]=not out["risk"] and out["minimum"]>=16 and out["pairs"]>=192
    out.update(seconds=obj["seconds"],packet=PACKET,weights=obj["weights"])
    return out,details


def emit():
    from tokenizers import Tokenizer
    panels=sorted(report.DATA.glob("v2workspace*/north_*.json"))
    if not panels:
        return
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    stats=[]
    families=[]
    names=set()
    for p in panels:
        r=p.stem.removeprefix("north_")
        assert re.fullmatch("[a-z]+(?:wide|base|large)[123]",r) and r not in names
        names.add(r)
        obj=report.read(p.relative_to(report.DATA))
        train=report.read(p.with_name(r+".json").relative_to(report.DATA))
        out,details=measure(obj,train,r,codec)
        stats.append(out)
        families.extend(details)
    report.output("books_north.csv",stats)
    report.output("books_north_tasks.csv",families)
    print("checked",len(stats),"paired panels",len(stats)*640,"histories")


if __name__=="__main__":
    emit()
