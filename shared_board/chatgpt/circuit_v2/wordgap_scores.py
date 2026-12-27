"""WORDGAP. Extract yes/no evidence without exporting any generated text."""
import sys,re
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from education_scores import w,b,report,indexed,e,d
from tokenizers import Tokenizer
import test_wordgap_public as s
from test_wordgap_public import c


def source(i,a):
    if a in b.ARMS:return Path(f"v2worldschool{i}")/a
    if a in ("bluelift","bluechat"):return Path(f"v2{a}{i}")
    assert a in ("parent","instruction_following","chat")
    return Path(f"v2blueleaf{i}")/a


def compare(q,own,twin):
    words=re.findall("[a-z]+",q["text"].casefold())
    blank=q["reason"]=="end"and not q["ids"]
    def check(goal):
        if not goal:return int(blank),int(blank)
        keys=goal.casefold().split()
        assert len(keys)and all(re.fullmatch("[a-z]+",k)for k in keys)
        yes=any(words[j:j+len(keys)]==keys for j in range(len(words)))
        return int(yes),e.score.grade.short(q,goal)
    x,a=check(own)
    y,b=check(twin)
    return dict(own=x,other=y,exact=a,opposite=b,empty=int(blank),cut=int(q["reason"]!="end"))


def tests():
    def q(t,cut=False):
        return dict(text=t,ids=[]if not t else[8],reason="limit"if cut else"end")
    assert compare(q("RED."),"red","green")["exact"]
    assert not compare(q("reading"),"read","red")["own"]
    assert compare(q("red, green"),"red","green")["other"]
    assert compare(q("I pick red green"),"red green","green red")["own"]
    assert not compare(q("not red"),"red","green")["exact"]
    assert compare(q("not red"),"red","green")["own"]
    assert not compare(q(" "),"","apple")["own"]
    assert compare(q(""),"","apple")["exact"]
    assert not compare(q("red",True),"red","green")["exact"]


def visit(t,k,link,tokenizer):
    i,a,n=k
    loc=source(i,a)
    def part(suffix):
        return indexed(loc/f"ordinary{n}_{suffix}.json")
    main,h=part("exam")
    again,r=part("repeat")
    log,y=part("answers")
    v=main["proof"]
    assert (h,r,y)==(link["first"],link["again"],link["source"])
    assert v==again["proof"]and v["whole"]==link["writer"]and v["file"]==y
    assert v["input"]==link["input"]and v["history"]==link["proof"]==w.stamp(log)
    assert v["summary"]==e.totals(log)
    for name,stamp in v["programs"].items():assert w.digest(Path(__file__).with_name(name+".py"))==stamp
    cards=c.dataset()
    assert v["deck"]==d.DECK==c.digest(cards)
    mask=w.read(report.DATA/f"v2seafoldcourse{i}"/"queries.json")["legal"]
    decoded=[]
    for j in range(16):
        group=log[str(j)]
        turns=[list(e.decode(q,tokenizer,mask,12))for q in group["trace"]]
        for f,replies in enumerate(zip(*turns,strict=True)):
            case=12*j+f
            assert e.judge(cards[case],replies)==group["rows"][f]
            decoded.append(replies[-1])
    assert len(decoded)==192
    goal=lambda u:cards[u]["turns"][-1][1]
    key=s.tag(k)
    t["sources"].append(dict(**key,first=h,again=r,writer=v["whole"],source=y,
                             proof=v["history"],input=v["input"],casebook=v["deck"]))
    for case,(q,card)in enumerate(zip(decoded,cards,strict=True)):
        z=compare(q,goal(case),goal(case^1))
        norm=e.score.grade.c.short
        same=int(norm(q["text"])==norm(decoded[case^1]["text"]))
        assert card["kind"]==cards[case^1]["kind"]and card["i"]==cards[case^1]["i"]
        rot="r"
        for shift in range(1,12):
            j=case//24*24+(case+2*shift)%24
            assert cards[j]["kind"]==card["kind"]and j%2==case%2 and cards[j]["i"]!=card["i"]
            p=compare(q,goal(j),goal(j^1))
            rot+=str(int(p["own"]and not p["other"]and not p["cut"]))
        t["flags"].append(dict(**key,case=case,task=card["kind"],same=same,rotate=rot,**z))


def emit():
    tests()
    t=defaultdict(list)
    path=report.DATA/"v2books/edition1/alphabet.json"
    assert w.digest(path)==b.ALPHABET
    tokenizer=Tokenizer.from_file(str(path))
    links,_=s.prior()
    for k,v in sorted(links.items()):visit(t,k,v,tokenizer)
    s.grade(t)
    for k,vals in t.items():
        for j in range(0,len(vals),800):
            report.output(f"wordgap_{k}_{1+j//800:03d}.csv",vals[j:j+800])
    print("WORDGAP",len(t["sources"]),t["decision"])


if __name__=="__main__":emit()
