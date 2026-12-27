"""WITNESSBOOK. Does varying a self-introduced name predict a different answer?
python -I -B witnessbook.py INPUTS TRIALS
python -I -B witnessbook.py test
Outputs are local equality labels and counts. No names, stories or tokens.
"""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import quillfoil as u
from quillfoil import c, report, official


def match(a,b):
    # After story a, would the generated name answer satisfy a question about b?
    return int(a["reply"]!=0 and a["reply"]==b["identity"])


def frequency(rows):
    assert len(rows)==96
    eligible=lambda r:r["listed"] and r["ended"] and r["identity"]
    active=[r["identity"]for r in rows if r["active"]]
    labels=[r["identity"] for r in rows if r["identity"]]
    best=max(Counter(r["identity"]for r in rows if eligible(r)).values(),default=0)
    peak=max(Counter(labels).values(),default=0)
    return dict(n=len(rows),valid=len(labels),missing=96-len(labels),distinct=len(set(labels)),
                peak=peak,kept=len(active),variety=len(set(active)),best=best,gain=len(active)-best,
                exact=sum(r["remember"] for r in rows),final=sum(r["final"] for r in rows),
                combined=sum(r["active"]*r["final"] for r in rows))


def test_cross(rows,same):
    # All ordered pairings. Invalid introductions and missed stops stay in denominators.
    pairs=[(x,y) for x in rows for y in rows if x is not y and (x["j"]==y["j"])==same]
    assert len(pairs)==96*(7 if same else 88)
    correct=sum(match(x,y)for x,y in pairs)
    paired=sum(match(x,y)*x["listed"]*x["ended"] for x,y in pairs)
    comparable=sum(match(x,y)*y["listed"]*y["ended"] for x,y in pairs)
    wrong_then_win=sum((1-match(x,x))*match(x,y) for x,y in pairs)
    original=sum(match(x,x)*x["listed"]*x["ended"] for x,y in pairs)
    return dict(scope="world" if same else "outside",n=len(pairs),exact=correct,
                source_active=paired,donor_active=comparable,recovered=wrong_then_win,
                original=original)


def test_pair(pairs):
    present=lambda a,b:bool(a["identity"] and b["identity"])
    changed=[(a,b)for a,b in pairs if present(a,b)and a["identity"]!=b["identity"]]
    same=sum(present(a,b) and a["identity"]==b["identity"] for a,b in pairs)
    return dict(n=len(pairs),same=same,missing=len(pairs)-len(changed)-same,different=len(changed),
        correct=sum(a["remember"]*b["remember"]for a,b in changed),
        active=sum(a["active"]*b["active"]for a,b in changed),
        both_roles=sum(a["active"]*b["active"]*a["final"]*b["final"]for a,b in changed),
        same_wrong=sum(a["reply"]==b["reply"] and bool(a["reply"])for a,b in changed),
        reversed=sum(match(a,b)*match(b,a)for a,b in changed))


def summarize(rows):
    indexed={u.head(r):r for r in official("items")}
    source={u.head(r):r for r in u.collect("sources")}
    assert len(rows)==len(indexed)==len(source) and set(indexed)==set(source)
    book={}
    for row in rows:
        v={k:str(x)for k,x in row.items()}
        t=u.head(v)
        a=indexed[t]
        assert t not in book and a["story"]==v["story"]==source[t]["story"]
        data={k:int(a[k])for k in ("named","listed","ended","active","remember","person","final")}
        data.update(j=int(v["j"]),group=v["group"],identity=int(v["identity"]),reply=int(v["reply"]),
                    other=int(v["other"]),pieces=source[t]["pieces"])
        assert data["final"]+data["other"]<=1 and data["other"] in (0,1)
        assert data["named"]==int(bool(data["identity"]))
        assert match(data,data)==data["remember"]
        assert data["active"]==data["listed"]*data["ended"]*data["remember"]
        book[t]=data
    out=defaultdict(list)
    for seed in sorted({t[0] for t in book}):
        ids={d["identity"]for t,d in book.items()if t[0]==seed}-{0}
        assert sorted(ids)==list(range(1,len(ids)+1))
        assert all(d["reply"] in ids|{0} for t,d in book.items() if t[0]==seed)
        for mode in c.MODES:
            tag=dict(seed=seed,mode=mode)
            group=[book[seed,mode,k,str(j)]for j in range(12)for k in c.GROUPS]
            measure=frequency(group)
            out["names"].append(dict(**tag,**measure))
            for same in (True,False):
                out["controls"].append(dict(**tag,**test_cross(group,same)))
            pairs=[(x,y) for x,y in combinations(group,2)if x["j"]==y["j"]]
            assert len(pairs)==336
            single=[]
            for j,axis in enumerate(u.EDITS):
                sel=[(x,y)for x,y in pairs if int(x["group"],2)^int(y["group"],2)==(4>>j)]
                assert len(sel)==48
                single.extend(sel)
                scores=test_pair(sel)
                out["switches"].append(dict(**tag,axis=axis,**scores))
                if mode=="blind" and j==2:
                    assert scores["different"]==0 and all(x["pieces"]==y["pieces"] for x,y in sel)
                if j==0:
                    for flag in (0,1):
                        part=[(x,y)for x,y in sel if int(x["pieces"]==y["pieces"])==flag]
                        direct=lambda a,b:a["person"]*b["person"]
                        final=lambda a,b:a["final"]*b["final"]
                        out["owners"].append(dict(**tag,identical=flag,n=len(part),
                            direct=sum(direct(x,y) for x,y in part),later=sum(final(x,y) for x,y in part),
                            retained=sum(direct(x,y)*final(x,y) for x,y in part),
                            same_known=sum(x["final"]*y["other"]+x["other"]*y["final"] for x,y in part),
                            reversed=sum(x["other"]*y["other"] for x,y in part)))
            exact=test_pair(single)
            out["switches"].append(dict(**tag,axis="one",**exact))
            out["switches"].append(dict(**tag,axis="all",**test_pair(pairs)))
            passed=int(measure["variety"]>=8 and measure["gain"]>=20 and exact["different"]>=8
                       and 4*exact["correct"]>=3*exact["different"])
            out["tests"].append(dict(**tag,dominant=int(2*measure["peak"]>=96),
                scored_names=measure["variety"],over_fixed=measure["gain"],
                eligible=exact["different"],both=exact["correct"],strict=exact["active"],passed=passed))
    return out


def emit(src,out):
    from fieldkit_scores import Tokenizer,load,stamp,sha,both,g
    tok=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
    rows=[]
    for run in official("runs"):
        seed=int(run["seed"])
        path=out/f"v2fieldkit{seed}"
        proof=both(path)[0]
        for k,name in (("exam","exam"),("repeat","repeat"),("tape","tapes")):
            assert sha(path/(name+".json"))==run[k]
        assert proof["tapes"]==run["tape"]
        legal=load(src/f"v2seafoldcourse{seed}/queries.json")["legal"]
        assert stamp(legal)==run["mask"]==proof["mask"]
        data=load(path/"tapes.json")
        assert g.grade(c.cases(),data,tok,legal)==proof["rows"]
        temp=[]
        ids={}
        for mode in c.MODES:
            for key in c.GROUPS:
                raw=data[mode][key]
                stories=g.decode(raw["replies"]["story"],tok,legal,768)
                who,owner=[g.decode(turn,tok,legal,12)for turn in raw["after"][1:]]
                for j,(story,w,a)in enumerate(zip(stories,who,owner,strict=True)):
                    q=c.create(j,key,mode)
                    _,name=g.prose(q,story)
                    identity=ids.setdefault(name,len(ids)+1)if name else 0
                    reply=g.earlier.short(w["text"])if w["reason"]=="end"else ""
                    temp.append((dict(seed=seed,mode=mode,group=key,j=j,identity=identity,
                          story=c.stamp(story),other=g.short(a,q["other"])),reply))
        rows.extend(dict(row,reply=ids.get(ans,0))for row,ans in temp)
    tables=summarize(rows)
    tables["sources"]=rows
    for tag,lines in tables.items():
        for j in range(0,len(lines),384):
            report.output(f"witnessbook_{tag}_{1+j//384:03d}.csv",lines[j:j+384])
    print("WITNESSBOOK",len(rows),"private histories checked")


def collect(tag):
    files=(report.HERE/"metrics").glob("witnessbook_"+tag+"_???.csv")
    return [r for p in sorted(files) for r in u.read_file(p)]


def check():
    def row(identity,reply):
        return dict(identity=identity,reply=reply,remember=int(identity==reply and identity!=0),
                    listed=1,ended=1,active=int(identity==reply and identity!=0),final=0)
    a,b=row(1,1),row(2,2)
    assert test_pair([(a,b)])["correct"]==1
    assert test_pair([(a,a)])["same"]==1
    assert test_pair([(a,row(2,1))])["same_wrong"]==1
    assert test_pair([(row(1,2),row(2,1))])["reversed"]==1
    assert test_pair([(a,row(0,0))])["missing"]==1
    assert frequency([a]*96)["gain"]==0
    assert frequency([a,b]*48)["gain"]==48
    print("WITNESSBOOK fixed, changing, incorrect and swapped answer fixtures passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:check()
    elif sys.argv[1:]==["test"]:
        result=summarize(collect("sources"))
        for k,v in result.items():
            assert [{n:str(j)for n,j in row.items()} for row in v]==collect(k)
        print("WITNESSBOOK",len(result["names"]),"summary rows verified")
    else:
        assert len(sys.argv)==3
        emit(*map(Path,sys.argv[1:]))
