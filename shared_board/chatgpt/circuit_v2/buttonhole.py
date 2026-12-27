"""BUTTONHOLE. Attribute failed beginnings and raw illegal outputs to a position."""
from pathlib import Path
import sys,json,hashlib,itertools
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
from brocade_counts import short,BRANCH
from treadle_cases import Lexicon,exam,pin,c,HELD
from report import output

ARMS=("parent","echo","carry")
TASK="buttonhole"
KINDS=("exact","silent","other_first","partial","remainder")


def sha(x):return hashlib.sha256(x).hexdigest()


def answer(sample,k,lex):
    seq=sample["tape"]["ids"][k]
    sent=[t for t in seq if t!=-1]
    n=len(sent)
    attempts=sample["attempt"][k][:n]
    route=sample["routes"][k][:n]
    blocked=sum(a!=b for a,b in zip(attempts,sent,strict=True))
    assert sample["tape"]["bad"][k]==blocked and 3 not in sent[:-1]
    assert all(lex.legal[t]and (u==t or not lex.legal[u])for t,u in zip(sent,attempts))
    done=sent[-1]==3
    ids=sent[:-1]if done else sent
    return lex.decode(ids),ids,done,attempts,route,blocked


def count_bad(public,i,a,group,panel,j,info,query,before=None):
    count=0
    for k,v in info.items():
        preferred=v[1]+[3]*int(v[2])
        for n,(raw,applied)in enumerate(zip(v[3],preferred,strict=True)):
            if raw==applied:continue
            count+=1
            code=("boundary"if raw==0 else "input"if raw==1 else "output"if raw==2 else
                  "reserved"if raw<8 else "inactive")
            public["blocked"].append(dict(seed=i,arm=a,section=group,panel=panel,j=j,role=k,
                 ordinal=n,previous_stop=before.get(k,-1)if before else -1,replacement_stop=int(applied==3),
                 also_ended=int(v[2]),kind=code,route=v[4][n],answer=pin(v),record=query))
    return count


def collect(home,public,i,a,r,prior):
    d=home/"v2treadle27"/str(i)/a
    first,second=[(d/(k+".json")).read_bytes()for k in ("exam","repeat")]
    x,y=map(json.loads,(first,second))
    proof=x["proof"]
    assert proof==y["proof"]and sha(second)==r["replay"]
    assert sha(json.dumps(proof,sort_keys=True,allow_nan=False).encode())==x["stamp"]==y["stamp"]==r["exam"]
    assert proof["pin"]["arm"]==a and proof["pin"]["seed"]==i and proof["weights"]==r["model"]
    lex=Lexicon(home,i)
    tag=dict(seed=i,arm=a)
    original=lambda what:prior[what][i,a]
    nblocked=len(public["blocked"])
    for j,example in enumerate(exam(lex,i)):
        q=proof["novel"][str(j-j%12)]
        intro,b,h,s=[answer(t,j%12,lex)for t in (q["intro"],*(q["returned"][str(m)]for m in range(3)))]
        info=dict(start=intro,holder=b,place=h,stop=s)
        v=original("names")[j]
        assert v["j"]==j and pin(list(info.values()))==v["proof"]and pin(example)==v["line"]
        follows={k:int(intro[2])for k in ("holder","place","stop")}
        assert count_bad(public,i,a,"names","fresh",j,info,v["proof"],follows)==v["bad"]
        for k,z in enumerate((b,h)):
            role=("holder","place")[k]
            word=example[2][0][k+1]
            pattern=example[1][k].replace(example[2][0][0],"~")
            frames=HELD[k]if j>=48 else c.ASK[role]
            assert pattern in frames
            expected=list(lex.ids(word))
            sent=z[1]
            right=int(short(z,word))
            assert right==v[role]
            first_ok=int(bool(sent)and expected[0]==sent[0])
            diff=next((p for p,(xx,yy)in enumerate(itertools.zip_longest(sent,expected))if xx!=yy),-1)
            group=("exact"if right else "silent"if not sent else "other_first"if not first_ok else
                   "partial"if z[2]and len(sent)<len(expected)and expected[:len(sent)]==sent else "remainder")
            public["words"].append(dict(**tag,j=j,role=role,style="held"if j>=48 else"usual",form=frames.index(pattern),
                  expected=len(expected),sent=len(sent),available=q["marks"][k][j%12],correct=right,first=first_ok,
                  route=z[4][0],error=diff,kind=group,stopped=int(z[2]),reply=pin(z),row=v["proof"]))
    if a!="parent":
        for v in original("visits"):
            panel=v["panel"]
            j=v["j"]
            q=proof["panels"][panel][str(j-j%12)]
            os=[answer(z,j%12,lex)for z in q["before"]]
            phone={k:answer(q["arms"]["normal"][k],j%12,lex)for k in BRANCH}
            assert pin([os,phone])==v["proof"]
            z={**{"start"+str(n):t for n,t in enumerate(os)},**phone}
            follows={k:int(os[-1][2])for k in BRANCH}
            follows["follow"]=int(phone[c.TALE][2])
            if len(os)>1:follows["start1"]=int(os[0][2])
            assert count_bad(public,i,a,"visits",panel,j,z,v["proof"],follows)==v["bad"]
        for v in original("answers"):
            j,panel,pos=v["j"],v["panel"],v["position"]
            part=proof["prompts"][panel][str(j-j%12)]
            def value(word):return answer(part[word],j%12,lex)
            start=value(pos+"_start")if pos!="cold"else None
            direct,later=(value("direct"),value("later"))if pos=="account"else(None,None)
            group=dict(start=start,direct=direct,later=later,response=value(pos))
            assert pin(tuple(group.values()))==v["proof"]
            valid={k:q for k,q in group.items()if q is not None}
            follows={"response":int(start[2]),"direct":int(start[2])}if start else {}
            follows["later"]=int(group["response"][2])
            assert count_bad(public,i,a,"answers",panel+"_"+pos,j,valid,v["proof"],follows)==v["bad"]
        for v in original("earlier"):
            j=v["j"]
            part=proof["legacy"]["book"][str(j//12)]
            steps={str(k):answer(s,j%12,lex)for k,s in enumerate(part["steps"])}
            assert pin(list(steps.values()))==v["trace"]
            follows={str(m):int(steps[str(m-1)][2])for m in range(1,len(steps))}
            found=count_bad(public,i,a,"earlier",v["kind"],j,steps,v["trace"],follows)
            assert found==v["blocked"]
    public["runs"].append(dict(**tag,exam=r["exam"],replay=r["replay"],model=r["model"],
                               banned=len(public["blocked"])-nblocked))


def counts(table):
    data=defaultdict(list)
    blocks=buckets(table.get("blocked",[]),"seed","arm")
    words=buckets(table["words"],"seed","arm")
    for r in table["runs"]:
        i,a=r["seed"],r["arm"]
        v=words[i,a]
        assert len(v)==192 and all(x["kind"]in KINDS for x in v)
        assert len(blocks[i,a])==r["banned"]
        tags=dict(seed=i,arm=a)
        for (role,style),part in sorted(buckets(v,"role","style").items()):
            assert len(part)==48
            for form,group in [("all",part),*[(n[0],z)for n,z in sorted(buckets(part,"form").items())]]:
                total={k:sum(x["kind"]==k for x in group)for k in KINDS}
                assert sum(total.values())==len(group)
                data["summary"].append(dict(**tags,role=role,style=style,form=form,n=len(group),
                    first=sum(z["first"]for z in group),available=sum(z["available"]for z in group),
                    silent_with_signal=sum(z["kind"]=="silent"and z["available"]for z in group),**total))
        for section in ("visits","names","answers","earlier"):
            blocked=[z for z in blocks[i,a]if z["section"]==section]
            data["safety"].append(dict(**tags,section=section,blocked=len(blocked),
                at_start=sum(not z["ordinal"]for z in blocked),at_end=sum(z["replacement_stop"]for z in blocked)))
    return data


def grade(home):
    public=defaultdict(list)
    prior={k:buckets(rows(k,"treadle"),"seed","arm")for k in ("names","visits","answers","earlier")}
    for r in rows("runs","treadle"):
        collect(home,public,r["seed"],r["arm"],r,prior)
    public.update(counts(public))
    for k,v in public.items():
        for j in range(0,len(v),480):output(f"{TASK}_{k}_{1+j//480:03d}.csv",v[j:j+480])


def verify():
    table={k:list(rows(k,TASK))for k in ("runs","words","blocked")}
    assert table["runs"]
    sources={(r["seed"],r["arm"]):r for r in rows("runs","treadle")}
    ref={(r["seed"],r["arm"],r["j"]):r for r in rows("names","treadle")}
    for q in table["runs"]:
        r=sources[q["seed"],q["arm"]]
        for k in ("model","exam","replay"):assert q[k]==r[k]
    for x in table["words"]:
        v=ref[x["seed"],x["arm"],x["j"]]
        assert v["proof"]==x["row"]and v[x["role"]]==x["correct"]
    for k,v in counts(table).items():assert v==list(rows(k,TASK)),k
    print("BUTTONHOLE",len(table["runs"]),"fits",len(table["words"]),"word trials",len(table["blocked"]),"blocked symbols")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:grade(Path(sys.argv[1]))
    verify()
