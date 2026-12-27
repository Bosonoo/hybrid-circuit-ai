"""QUILLFOIL. Inspect paired FIELDKIT generations without replaying the writer.
python -I -B quillfoil.py INPUTS TRIALS
python -I -B quillfoil.py test
The private stage reads only the tokenizer, legal mask and verified artificial exams.
"""
from pathlib import Path
import csv,sys
from collections import defaultdict,Counter

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import fieldkit_cases as c
from test_fieldkit_public import load as official, recount

EDITS=("person","device","mapping")
SUMMARY=("same","long_pair","same32","same_words","masked","same_stop","same_rejects",
         "direct","device","function","own_only","reuse","follow","final","event","correct_mapped",
         "direct_final","direct_lost","direct_mentions","direct_skipped","direct_reuse","direct_event",
         "nonzero","before32","both_single","active_known")


def inspect(i,q,visible,mask,course,code,tok):
    import fieldkit_grade as g
    person=q["person"].lower()
    other=q["other"].lower()
    words=tuple(g.earlier.words(visible["text"]))
    redacted=tuple("_" if w in (person,other) else w for w in words)
    assert int(person in words)==int(course["mentions"])
    assert len(words)==int(course["words"])
    assert (visible["reason"]=="end")==bool(int(course["ended"]))
    assert c.stamp(visible)==course["story"]
    # Check reachability of each short reply with the real legal list and stop.
    sizes={}
    for field in g.GOALS:
        s=q[field]
        choices=[code(s),tuple(r for ch in s for r in code(ch))]
        success=0
        for attempt,seq in enumerate(choices,1):
            if len(seq)>=12 or not mask[3] or not all(mask[n] for n in seq):continue
            assert tok.decode([v-8 for v in seq])==s
            success=attempt
            sizes[field+"_size"]=len(seq)+1
            break
        sizes[field+"_encoding"]=success
        if not success:sizes[field+"_size"]=0
    return dict(seed=i,mode=q["mode"],group=q["key"],j=q["j"],story=course["story"],
                absent_rival=int(other not in words),length=len(visible["ids"]),
                blocked=visible["blocked"],lexical=c.stamp(words),masked=c.stamp(redacted),
                pieces=c.stamp(visible["ids"]),opening=c.stamp(visible["ids"][:32]),**sizes)


def head(v):
    return (v["seed"],v["mode"],v["group"],v["j"])


def compare(left,right,n):
    a,b=left,right
    both=lambda k:int(a[k])*int(b[k])
    same=lambda k:int(a[k]==b[k])
    p=both("person")
    unique=both("mentions")*both("absent_rival")
    seen=both("listed")*both("ended")
    active=both("active")
    assert active<=seen
    long_pair=int(min(int(a["length"]),int(b["length"]))>=32)
    same32=long_pair*same("opening")
    if same("pieces"):
        assert same("length") and same("opening") and same("lexical") and same("masked")
        if n==0:assert not unique
    return dict(same=same("pieces"),long_pair=long_pair,same32=same32,same_words=same("lexical"),
          masked=same("masked"),same_stop=same("ended"),same_rejects=same("blocked"),
          direct=p,device=both("device"),function=both("mechanism"),own_only=unique,
          reuse=active,follow=seen,final=both("final"),event=both("event"),
          correct_mapped=both("verb")*both("result")*both("event"),
          direct_final=p*both("final"),direct_lost=p*(1-both("final")),
          direct_mentions=p*unique,direct_skipped=p*(1-unique),direct_reuse=p*active,
          direct_event=p*both("event"),nonzero=int(min(int(a["length"]),int(b["length"]))>0),
          before32=long_pair-same32,both_single=both("named"),active_known=active*both("final"))


def derive(rows):
    records=official("items")
    lookup={head(v):v for v in records}
    assert len(lookup)==len(records)==len(rows)
    origins={v["seed"]:v for v in official("runs")}
    assert 1<=len(origins)<=3
    merged={}
    counts=Counter()
    summary=defaultdict(list)
    for raw in rows:
        d={k:str(v)for k,v in raw.items()}
        k=head(d)
        assert k not in merged
        v=lookup[k]
        assert all(len(d[h])==64 for h in ("story","pieces","opening","lexical","masked"))
        assert v["story"]==d["story"]
        assert 0<=int(d["blocked"])<=int(v["blocked"])
        assert int(d["absent_rival"]) in (0,1)
        assert (0<=int(d["length"])<768 if int(v["ended"]) else int(d["length"])==768)
        for f in ("person","device","verb","result"):
            e=int(d[f+"_encoding"])
            assert e in (0,1,2) and ((1<int(d[f+"_size"])<=12)if e else not int(d[f+"_size"]))
            counts[k[0],f,e]+=1
        merged[k]=dict(v,**{n:x for n,x in d.items() if n!="blocked"})
        merged[k]["blocked"]=d["blocked"]
    for i,source in origins.items():
        source_rows=[v for v in records if v["seed"]==i]
        assert len(source_rows)==192
        checks=recount(source_rows)
        assert [dict(seed=i,**{n:str(v) for n,v in r.items()}) for r in checks]==[
            m for m in official("summary") if m["seed"]==i]
        for f in ("person","device","verb","result"):
            v=[counts[i,f,j]for j in (0,1,2)]
            assert sum(v)==192
            summary["access"].append(dict(seed=i,kind=f,n=sum(v),ordinary=v[1],letters=v[2],
                                          unproved=v[0],exam=source["exam"]))
        for mode in c.MODES:
            for n,axis in enumerate(EDITS):
                group=[]
                for key in c.GROUPS:
                    if key[n]=="1":continue
                    flip=key[:n]+"1"+key[n+1:]
                    for j in range(12):
                        a,b=(merged[i,mode,s,str(j)]for s in (key,flip))
                        flags=compare(a,b,n)
                        if mode=="blind" and n==2:
                            assert flags["same"] and a["outcome"]==b["outcome"]
                            assert not flags["function"] and not flags["event"]
                        group.append(flags)
                        summary["pairs"].append(dict(seed=i,mode=mode,axis=axis,group=key,j=j,**flags))
                assert len(group)==48
                s={n:sum(r[n]for r in group)for n in SUMMARY}
                assert s["direct_final"]+s["direct_lost"]==s["direct"]
                assert s["direct_mentions"]+s["direct_skipped"]==s["direct"]
                summary["changes"].append(dict(seed=i,mode=mode,axis=axis,n=48,**s))
                if mode=="taught" and axis=="person":
                    enough=int(s["direct"]>=8)
                    summary["diagnosis"].append(dict(seed=i,eligible=enough,direct=s["direct"],
                        later=s["direct_final"],single=s["direct_mentions"],
                        retained_low=enough*int(2*s["direct_final"]<s["direct"]),
                        single_low=enough*int(2*s["direct_mentions"]<s["direct"])))
    return summary


def emit(src,out):
    from fieldkit_scores import b,Tokenizer,sha,load,stamp,both,f,g
    ids=b.encoder(src)
    tok=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
    cases=c.cases()
    assert c.check(cases)==f.FIXED and c.stamp(c.stimuli(cases,ids))==f.INPUTS
    records=official("items")
    rows=[]
    for r in official("runs"):
        i=int(r["seed"])
        d=out/f"v2fieldkit{i}"
        for role,file in (("exam","exam"),("repeat","repeat"),("tape","tapes")):
            assert sha(d/(file+".json"))==r[role]
        proof=both(d)[0]
        assert proof["ref"]["whole"]==r["writer"] and proof["tapes"]==r["tape"]
        legal=load(src/f"v2seafoldcourse{i}/queries.json")["legal"]
        assert stamp(legal)==r["mask"]==proof["mask"]
        data=load(d/"tapes.json")
        scores=g.grade(cases,data,tok,legal)
        assert scores==proof["rows"]
        assert [dict(seed=str(i),**{n:str(v) for n,v in s.items()}) for s in scores]==[
             u for u in records if u["seed"]==r["seed"]]
        indexed={(u["mode"],u["group"],u["j"]):u for u in scores}
        for mode in c.MODES:
            for key in c.GROUPS:
                raw=data[mode][key]["replies"]["story"]
                decoded=g.decode(raw,tok,legal,768)
                for j,(v,q) in enumerate(zip(decoded,cases[mode][key],strict=True)):
                    rows.append(inspect(i,q,v,legal,indexed[mode,key,j],ids,tok))
    saved=derive(rows)
    saved["sources"]=rows
    for tag,table in saved.items():
        for j in range(0,len(table),432):
            report.output(f"quillfoil_{tag}_{1+j//432:03d}.csv",table[j:j+432])
    print("QUILLFOIL",len(rows),"verified stories",len(saved["pairs"]),"switches")


def collect(k):
    return [r for p in sorted((report.HERE/"metrics").glob("quillfoil_"+k+"_???.csv"))
            for r in read_file(p)]


def read_file(p):
    with p.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))


def fixture():
    k=("person mentions absent_rival listed ended active device mechanism final event verb result named").split()
    a=dict.fromkeys(k,1)
    a.update(pieces="a",length=40,opening="a",lexical="a",masked="m",blocked=0)
    b=dict(a,pieces="b",opening="b",lexical="b",final=0)
    t=compare(a,b,0)
    assert set(t)==set(SUMMARY)
    assert t["direct_lost"] and t["direct_mentions"] and t["masked"] and not t["same"]
    assert not compare(a,dict(b,mentions=0),0)["direct_mentions"]
    try:compare(a,a,0)
    except AssertionError:pass
    else:raise AssertionError("identical words cannot name each different person alone")
    print("QUILLFOIL altered actors, same and different histories checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:fixture()
    elif sys.argv[1:]==["test"]:
        v=derive(collect("sources"))
        for k,table in v.items():
            assert [{n:str(val)for n,val in r.items()} for r in table]==collect(k)
        print("QUILLFOIL",len(v["pairs"]),"paired differences reconstructed")
    else:
        assert len(sys.argv)==3
        emit(*map(Path,sys.argv[1:]))
