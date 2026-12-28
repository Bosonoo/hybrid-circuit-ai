"""Post hoc. Does moving the problem displace the measured place? No change to gates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
from loom_counts import rows,buckets
from report import output
from promptbook_counts import PROBLEM,deck,BRANCH,pin


def feature(words,site):
    return any(t==site and any(q.lower()in ("at","in","to","near","by","outside","inside","through")
               for q in words[max(0,j-2):j])for j,t in enumerate(words))


def sites(s,roles):
    (item,person,site),(_,other,_)=roles
    sentences=g.sentences(s[0])
    flat=[w for row in sentences for w in row]
    pos=next((j for j,p in enumerate(sentences,1)if feature(p,site)),0)
    need=next((j for j,p in enumerate(g.segments(s[0]),1)if p in PROBLEM),0)
    ok=int(s[2]and item in flat and person in flat and other not in flat)
    return dict(where=pos,problem_at=need,actor=int(person in flat),object=int(item in flat),base=ok)


def count(block):
    ready=[]
    for r in block:
        a,t=r["where"],r["problem_at"]
        old=int(r["base"]and a==1)
        assert old==r["original"]
        assert r["passed"]==r["eligible"]*old and r["done"]==r["passed"]*r["other"]
        fix=int(a>0 and r["base"])
        assert fix>=old
        ready.append(dict(first=int(a==1),second=int(a==2),following=int(a>2),
            starts=int(t==1),later=int(t>1),actor=r["actor"],object=r["object"],
            facts=old,anywhere=fix,effect=r["effect"],passed=r["passed"],
            rescored=fix*r["eligible"],visits=r["done"],rescored_visits=fix*r["eligible"]*r["other"]))
    return dict(n=len(block),**{k:sum(r[k]for r in ready)for k in ready[0]},rows=pin(block))


def run(home):
    import leadoff_read as lead
    import overture_read as contrast
    from brocade_verify import Lexicon
    from brocade_report import answer
    for run in rows("writers","leadoff"):
        i=run["seed"]
        if run["arm"]!="lead":continue
        lex=Lexicon(home,i)
        for study,read,arm in (("overture",contrast,"contrast"),("leadoff",lead,"lead")):
            for a in (arm,arm+"_cut"):
                raw=read.path(home,i,a)
                proof=read.read(raw/"exam.json")["proof"]
                assert proof==read.read(raw/"repeat.json")["proof"]
                digest=pin(proof)
                assert any(r["seed"]==i and r["arm"]==a and r["exam"]==digest for r in rows("writers",study))
                def table(key):
                    return [r for r in rows(key,study)if r["seed"]==i and r["arm"]==a]
                main=table("answers")
                extras={(r["j"],r["branch"]):r for r in table("items")}
                assert len(main)==48 and len(extras)==24*len(BRANCH)
                for j,(_,_,roles,_)in enumerate(read.w.deck()):
                    k=j%12
                    s=answer(proof["records"][str(j-k)]["both"]["branches"]["story"]["log"],k,lex,read.LIMIT)
                    r=main[j]
                    assert r["story_text"]==pin(s[1])and r["j"]==j
                    yield dict(seed=i,arm=a,j=j,branch="earlier",group="earlier",source=pin(s[1]),
                        original=r["fields"],eligible=r["outcome"]*r["normal_form"],effect=r["outcome"],
                        other=r["prior"]*r["withdraw"]*(1-r["fault"]),passed=r["story"],done=r["complete"],**sites(s,roles))
                for j,(_,roles,_,_)in enumerate(deck()):
                    k=j%12
                    for b in BRANCH:
                        r=extras[j,b]
                        if r["target"]<0:continue
                        s=answer(proof["events"][str(j-k)]["tasks"][b]["output"],k,lex,read.LIMIT)
                        assert r["story"]==pin(s[1])
                        yield dict(seed=i,arm=a,j=j,branch=b,group=r["group"],source=pin(s[1]),
                            original=r["facts"],eligible=r["ready"]*(1-int(bool(r["open_bad"]+r["story_bad"])))*
                            r["effect"]*r["plausible_form"],effect=r["effect"],other=r["later"]*(1-int(bool(r["next_bad"]))),
                            passed=r["strict"],done=r["whole"],**sites(s,roles))


def audit(path=None):
    assert feature(["By","the","lake"],"lake")and not feature(["lake"],"lake")
    if path is not None:
        data=list(run(path))
        assert data
        for j in range(0,len(data),480):output(f"leadoff_places_{j//480+1:03d}.csv",data[j:j+480])
        assert data==list(rows("places","leadoff"))
    data=list(rows("places","leadoff"))
    rows0=[]
    assert len(data)==len({(r["seed"],r["arm"],r["j"],r["branch"])for r in data})
    for (i,a,p),items in buckets(data,"seed","arm","group").items():
        assert len(items)==(48 if p in ("earlier","change")else 72)
        rows0.append(dict(seed=i,arm=a,panel=p,**count(items)))
    assert len(rows0)==8*len(list(rows("writers","leadoff")))
    if path is not None:output("leadoff_location_001.csv",rows0)
    assert rows0 and rows0==list(rows("location","leadoff"))
    print("Location audit",len(data),len(rows0))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1])if len(sys.argv)>1 else None)
