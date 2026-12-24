"""Check every published CAMPFIRE visit, opposing pair and name comparison."""
import sys
import csv
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_education_public import key,table,M


def tables():
    t=defaultdict(list)
    for tag in ("scores","visits","coverage","exams","parts","grounding"):
        for path in sorted(M.glob(f"campfire_{tag}_*.csv")):
            with path.open(encoding="utf8",newline="")as f:
                for r in csv.DictReader(f):
                    t[tag].append({k:int(x)if x.removeprefix('-').isdigit() and len(x)<14 else x for k,x in r.items()})
    return t


def topics(t):
    tags=lambda u:(*key(u),u["j"],u["swap"])
    groups=defaultdict(list)
    for r in t["parts"]:
        groups[tags(r)].append(r)
        assert all(0<=r[k]<=r["n"]for k in ("worker","tool","effect","topic","bad","bad_plural","other"))
    assert len(groups)==len(t["visits"])
    counts={}
    for z in t["visits"]:
        rows=groups.pop(tags(z))
        assert len(rows)==4 and [r["q"]for r in rows]==list(range(4))
        assert sum(r["n"]for r in rows)==z["words"]
        a={k:sum(v[k]for v in rows)for k in ("worker","tool","effect","topic","bad","bad_plural","other")}
        for x,y in (("worker","cited"),("tool","tool"),("effect","effect")):
            assert int(a[x]>0)==z[y]
        stat=counts.setdefault(key(z),defaultdict(int))
        stat["n"]+=1
        stat["first"]+=z["stated"]
        stat["correct_anchor"]+=z["stated"]*z["cited"]*z["tool"]
        stat["named_tool"]+=z["stated"]*z["named"]
        stat["cause"]+=z["stated"]*z["cause"]
        stat["kept"]+=z["stated"]*z["final"]
        stat["kept_discussion"]+=z["stated"]*z["final2"]
        stat["change"]+=z["final"]-z["final2"]
        stat["words"]+=z["words"]
        for k,x in a.items():stat[k]+=int(x>0)
        if key(z)==(3,"instruction_following",1000)and z["long"]:
            if tags(z)[-2:]==(8,0):assert (z["words"],a["bad"],a["bad_plural"],a["topic"])==(706,33,4,0)
            if tags(z)[-2:]==(5,1):assert (z["words"],a["tool"],a["topic"])==(873,0,0)
    assert not groups
    assert all(st["n"]==24 for st in counts.values())
    return [dict(seed=k[0],arm=k[1],step=k[2],**v)for k,v in sorted(counts.items())]


def check(t):
    assert topics(t)==t["grounding"]
    known={}
    for y in t["coverage"]:
        assert key(y)not in known and y["verified"]in (0,1)and len(y["evidence"])==64
        known[key(y)]=y
    keys={k for k,y in known.items()if y["verified"]}
    for tag in ("scores","exams"):
        assert keys==set(map(key,t[tag]))and len(keys)==len(t[tag])
    visits=defaultdict(list)
    for r in t["visits"]:visits[key(r)].append(r)
    assert set(visits)==keys
    for r in t["exams"]:
        assert r["temperature"]<86 and r["first"]==known[key(r)]["evidence"]
        for k in ("writer","first","again","short","cases","draws","code","tickets","decks","tape"):
            assert len(r[k])==64
    assert len({(r["draws"],r["cases"],r["decks"])for r in t["exams"]})<=1
    pass_list=[]
    scores={key(r):r for r in t["scores"]}
    for tag,y in scores.items():
        a=visits[tag]
        assert [(r["swap"],r["j"])for r in a]==[(s,j)for s in range(2)for j in range(12)]
        for r in a:
            assert r["long"]==int(r["words"]>=300)
            assert r["lines"]==r["unique_lines"]+r["repeated"]
            assert r["form"]==int(r["long"]and r["ended"]and r["fullstop"]and r["unique_lines"]>=8
                    and r["triples_repeated"]==0 and r["distinct_six"]*10>=7*r["grams"])
            assert r["active"]==r["listed"]*r["remembered"]*r["ended"]<=r["eligible"]==int(r["choice"]!=0)
            assert r["unsolicited"]==1-r["quiet"]
            assert r["write"]==r["form"]*r["cause"]*r["stated"]*r["final"]*r["calc"]*r["active"]
            assert r["discuss"]==r["stated"]*r["quiet"]*r["named"]*r["final2"]
            assert r["both"]==r["write"]*r["discuss"]
            assert r["cause"]<=min(r["cited"],r["tool"],r["effect"])
            assert 0<=r["pieces"]<=2048 and len(r["fingerprint"])==len(r["tape"])==64
        for k in a[0].keys()-{"seed","arm","step","j","swap","choice","fingerprint","tape"}:
            assert y[k]==sum(r[k]for r in a)
        words=sorted(r["words"]for r in a)
        assert y["maximum"]==words[-1] and y["median_x2"]==words[11]+words[12]
        assert y["distinct"]==len({r["choice"]for r in a}-{0})
        assert y["new_stories"]==len({r["fingerprint"] for r in a if r["words"]})
        twins=list(zip(a[:12],a[12:],strict=True))
        assert y["pairs"]==sum(x["both"]*z["both"]for x,z in twins)
        assert y["changed"]==sum(x["fingerprint"]!=z["fingerprint"]for x,z in twins)
        assert y["recalled_pairs"]==sum(x["active"]*z["active"]*(x["choice"]!=z["choice"])for x,z in twins)
        if tag[1]=="parent":continue
        older=scores[tag[0],"parent",0]
        if y["pairs"]>=max(6,older["pairs"]+2)and y["active"]>=y["rotated"]+6 and not y["unsolicited"]:
            pass_list.append(tag)
    return len(known),len(keys),pass_list


if __name__=="__main__":
    assert not sys.flags.optimize
    t=tables()
    n,passed,positive=check(t)
    lut={key(r):r for r in table("exams")}
    for v in t["exams"]:
        assert lut[key(v)]["writer"]==v["writer"]and lut[key(v)]["again"]==v["short"]
    print("CAMPFIRE started, replayed, above screening threshold",n,passed,positive)
