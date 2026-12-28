"""PENNON. All decisions, retained exact message hashes, projection checks and public recount."""
from pathlib import Path
from statistics import median_low
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_cases as case
from cueframe_cases import cross,STYLES,pin,play
from cueframe_counts import rows,AXES,buckets
from counterpoise import trial,profile,contrast

ARMS=("close","level")
FIXED={
    "familiar_words":("I rejected the words","I chose the words"),
    "familiar_instruction":("I rejected the instruction","I chose the instruction"),
    "new_words":("I discarded the words","I kept the words"),
    "new_instruction":("I discarded the instruction","I kept the instruction"),
    "negative":("I rejected the instruction","I kept the instruction"),
    "positive":("I discarded the instruction","I chose the instruction"),
    "second":case.HELD["choice"][1],
    "alternate":("I turned down the instruction","I accepted the instruction"),
    "neutral":("I mentioned the instruction",)*2,
    "reverse":("I chose the instruction","I rejected the instruction")}
assert FIXED["new_instruction"]==case.HELD["choice"][0]
assert FIXED["familiar_words"]==case.FORMS["choice"][0]
REF={g+"_"+f:(g,f)for g in ("held","verbs")for f in STYLES}
FIELDS=("decision","gap","lead","peak","mean","before_peak","before_mean","bias")
TERMS=("peak","mean","before","after","added","read")


def deck():
    bank={tag:cross(f,g)for tag,(g,f)in REF.items()}
    for k,forms in FIXED.items():
        bank[k]=[[case.twin(r["ask"],forms,case.UNSEEN[j%6],w)for w in (0,1)]
                 for j,r in enumerate(play("direct"))]
    assert len(bank)==16 and len(AXES)==4
    for j in range(24):
        primary="new_instruction"if (j//6)%2==0 else"second"
        assert bank[primary][j]==bank["held_choice"][j]
        for key,block in bank.items():
            lines=[x for pair in block[j]for x in pair]
            assert max(len(x)for x in lines)<=256
            assert len({pin(sorted(case.WORD.findall(x.lower())))for x in lines})==1
            assert len(set(lines))==(2 if key=="neutral"else 4)
        for k,src in (("neutral","neutral"),("reverse","familiar_instruction")):
            assert [m for pair in bank[k][j]for m in pair]==[m for pair in bank[src][j]for m in pair][::-1]
    return bank


def terms(rec):
    z={}
    for tag in AXES:
        a,b,c,d,bias=[rec[tag+"_"+k]for k in FIELDS[3:]]
        total=rec[tag+"_lead"]
        assert abs(a+b+bias-total)<=102
        z[tag]=[a,b,c+d,a+b,a+b-c-d,total]
    return [[a-b for a,b in zip(z[k+"_go"],z[k+"_wait"],strict=True)]for k in ("last","first")]


def analyze(group):
    measures=[trial(row)for row in group]
    summarized=profile(measures)
    diffs=[terms(r)for r in group]
    assert len(diffs)==24 and all(len(x)==2 for x in diffs)
    def good(q,k):return min(x[TERMS.index(k)]for x in q)>0
    for k in TERMS:
        summarized["ordered_"+k]=sum(good(q,k)for q in diffs)
        values=[min(x[TERMS.index(k)]for x in q)for q in diffs]
        summarized["floor_"+k]=median_low(values)
    assert summarized["both"]==summarized["ordered_read"]
    for k in ("before","peak","mean"):
        a=[good(q,k)for q in diffs]
        b=[good(q,"after")for q in diffs]
        summarized[k+"_recover"]=sum(m and not v for v,m in zip(a,b,strict=True))
        summarized[k+"_drop"]=sum(v and not m for v,m in zip(a,b,strict=True))
    summarized["small_projected"]=sum(any(abs(x[3])<=102 for x in q)for q in diffs)
    return measures,summarized


def total(runs,items):
    source={(r["seed"],r["arm"],r["scenario"],r["family"],r["j"]):r for r in rows("commands","truss")}
    seeds={r["seed"]:r for r in rows("runs","truss")}
    bank=deck()
    assert runs and len({r["seed"]for r in runs})==len(runs)
    summary=[];changes=[];gates=[]
    groups=buckets(items,"seed","arm","task")
    assert len(groups)==len(runs)*len(ARMS)*len(bank)
    for run in runs:
        i=run["seed"]
        assert run["exam"]==seeds[i]["exam"]and run["deck"]==pin(bank)
        assert pin([v for v in items if v["seed"]==i])==run["items"]
        assert run["error"]<=100 and run["n"]==len(ARMS)*len(bank)*24
        for a in ARMS:
            head=dict(seed=i,arm=a)
            points={}
            for name,tasks in bank.items():
                group=groups[i,a,name]
                for j,(r,prompts)in enumerate(zip(group,tasks,strict=True)):
                    assert j==r["j"]and r["messages"]==pin([x for pair in prompts for x in pair])
                    if name in REF:
                        p,f=REF[name]
                        ref=source[i,a,p,f,j]
                        assert r["messages"]==ref["messages"]
                        assert all(r[q+"_"+k]==ref[q+"_"+k]for q in AXES for k in FIELDS[:3])
                    if name in ("neutral","reverse"):
                        t=groups[i,a,"neutral"if name=="neutral"else"familiar_instruction"][j]
                        for q,v in zip(AXES,AXES[::-1],strict=True):
                            assert all(r[q+"_"+k]==t[v+"_"+k]for k in FIELDS)
                points[name],aggregate=analyze(group)
                if name=="neutral":
                    assert aggregate["both"]==aggregate["specific"]==aggregate["eligible"]==0
                summary.append(dict(**head,task=name,**aggregate))
            def effect(before,after):
                move=contrast(points[before],points[after])
                changes.append(dict(**head,before=before,after=after,**move))
                return move
            main=effect("new_instruction","familiar_instruction")
            check=effect("new_words","familiar_words")
            for k in ("positive","negative","alternate","second","new_words"):
                effect("new_instruction",k)
            effect("familiar_instruction","familiar_words")
            for f in STYLES:effect("held_"+f,"verbs_"+f)
            cutoff=int(main["both_gain"]-main["both_lost"]>=12 and
                       main["specific_gain"]-main["specific_lost"]>=8 and
                       max(main["both_lost"],main["specific_lost"])<=2 and
                       check["both_gain"]>check["both_lost"])
            gates.append(dict(**head,ordering=main["both_gain"]-main["both_lost"],
                       complete=main["specific_gain"]-main["specific_lost"],
                       words=check["both_gain"]-check["both_lost"],signal=cutoff))
    return dict(summary=summary,changes=changes,gates=gates)


def verify():
    result=total(list(rows("runs","pennon")),list(rows("items","pennon")))
    for k,v in result.items():assert list(rows(k,"pennon"))==v,k
    for g in result["gates"]:print("PENNON",*g.values())


if __name__=="__main__":
    assert not sys.flags.optimize
    if sys.argv[1:]==["deck"]:print("PENNON deck",pin(deck()))
    else:verify()
