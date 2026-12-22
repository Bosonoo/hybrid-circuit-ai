"""Write a local reading sheet for the first FLYLEAF choice and its controls.

Only counts, seeds, source hashes and positions enter the public report. This
reader never connects to a service. A private sheet contains generated examples.
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from autograph_cases import origin,kind,rows,signature,cues,PARENTS,FRESH,CHALLENGE
from selfname_cases import grade,LEX

OCCUPATIONS={r[0] for r in CHALLENGE}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def source(p,v,field,get):
    header=get(p/(v+".json"))
    raw=p/(v+".private")
    assert header[field]==digest(raw)
    return header,read(raw)


def clean(text):
    return [w.lower().removesuffix("'s") for w in LEX.findall(text)]


def lexical(text,who,q,prior):
    words=clean(text)
    index={who.lower():"<name>",q["job"]:"<job>",q["item"]:"<item>"}
    shape=tuple(index.get(v,v) for v in words)
    return shape,dict(job=int(q["job"] in words),item=int(q["item"] in words),
             words=len(words),repeated=int(text.strip()==prior.strip()),
             other_job=int(bool((set(words)&OCCUPATIONS)-{q["job"]})))


def analyse(h,a,i,get=read):
    p=lambda key:h/("v2"+key+a+str(i))
    root=p("flyleaf")
    approved=get(root/"restart.json")
    assert approved["first"]==digest(root/"result.json")
    verified=get(root/"result.json")
    totals={z["panel"]:z for z in verified["totals"] if z["mode"]=="early"}
    evidence=[]
    for v in FRESH:
        e,live=source(root,v,"private_proof",get)
        assert e["source"]==digest(p("turnpage")/(v+".json"))
        _,draft=source(p("autographreadindependent"),v,"proof",get)
        t,controls=source(p("turnpage"),v,"words",get)
        by={(z["draw"],z["j"],z["event"]):z for z in e["trace"]}
        assert len(by)==168
        for j,q in enumerate(rows(v)):
            names=[origin(kind(v),q,draft[str(d)]["opening"][j]) for d in (0,1)]
            for d in (0,1):
                z=str(d)
                who,other=names[d],names[1-d]
                before=draft[z]["opening"][j]["text"]
                reply={}
                for k in ("natural","change","hypothesis"):
                    r=by[d,j,k]
                    actual=live[z][k][j]
                    paths={name:block[j] for name,block in controls[z][k].items()}
                    assert r["response"]==signature(actual)
                    assert paths["own" if r["look"] else "direct"]==actual
                    assert paths["direct"]==paths["blank"]
                    assert r["initial"]==t["trace"][z][k]["memory"]
                    reply[k]=dict(actual=actual,paths=paths,record=r)
                b=reply["natural"]
                judge=lambda y,u,o:grade(q,"line",y,u,o)["exact"]
                direct=judge(b["paths"]["direct"],who,other)
                success=judge(b["actual"],who,other)
                alternate=judge(b["paths"]["other"],other,who)
                gain=int(success and not direct)
                strong=int(gain and who and other and who!=other and alternate or 0)
                shape,features=lexical(b["actual"]["text"],who,q,before)
                details=dict(actor=a,seed=i,panel=v,j=j,draw=d,valid=int(bool(who)),direct=direct,
                     looked=b["record"]["look"],chosen=success,gain=gain,harm=int(direct and not success),
                     strict=strong,**features,both=features["item"]*features["job"],
                     answer=b["record"]["response"],memory=b["record"]["initial"])
                evidence.append(dict(score=details,shape=shape,request=q,who=who,other=other,
                      opening=before,replies=reply,peer=draft[str(1-d)]["opening"][j]["text"]))
    assert len(evidence)==48
    scores=[row["score"] for row in evidence]
    for field in ("direct","gain","harm","strict"):
        assert sum(r[field] for r in scores)==totals["natural"][field],field
    assert sum(r["chosen"] for r in scores)==totals["natural"]["correct"]
    assert sum(r["looked"] for r in scores)==totals["natural"]["look"]
    table=[]
    for key in ("chosen","gain","strict"):
        subset=[r for r in evidence if r["score"][key]]
        shapes=Counter(r["shape"] for r in subset)
        table.append(dict(actor=a,seed=i,group=key,n=len(subset),distinct=len(shapes),
                     largest=max(shapes.values(),default=0),
                     **{f:sum(r["score"][f] for r in subset)
                        for f in ("job","item","both","other_job","repeated","words")},
                     approved=approved["first"],evidence=signature(scores)))
    return evidence,table


def quote(text):
    return "\n".join("    "+line for line in (text or "(empty)").splitlines())


def sheet(h,a,i):
    out,stats=analyse(h,a,i)
    lines=["# When the writer checks its own page",
      "Private reading copy · "+a+" · seed "+str(i),
      "The two versions start from the same request. The names and lines are the circuit's actual outputs. "
      "The examiner branches after the first draft, so a proposed rename and a possible rename are separate histories.",
      "The writer makes a private start on a reply. A learned electrical contact compares the first emerging word "
      "with a fading trace of earlier writing. A positive number asks to see the page. The simulated view opens "
      "through a supplied contact. It takes no pointer movement in this comparison.",
      "Read the complete sentence as well as the first word. To earn the original credit a sentence must start "
      "with the right name and mention either the supplied job or the item. Even a credited line may repeat an "
      "opening or lose the plot. The other page can induce a fluent mistake.",
      "## What happened on the 48 invitations"]
    for s in stats:
        label=dict(chosen="Credited replies",gain="Repairs",strict="Repairs with independent page evidence")[s["group"]]
        lines.append(f"{label} total {s['n']}. After substituting the requested roles, {s['distinct']} word "
                     f"patterns remain. The most common occurs {s['largest']} times.")
    lines.append("The first pair was selected to illustrate the result. All requests and both samples follow. "
                 "The comparisons below labelled as controls were run separately from the writer's choice.")
    order=sorted(out,key=lambda r:(not (r["score"]["panel"]=="begin" and r["score"]["j"]==3),
                      r["score"]["panel"],r["score"]["j"],r["score"]["draw"]))
    for r in order:
        s=r["score"]
        panel,j,d=s["panel"],s["j"],s["draw"]
        if d==0:
            lines.extend([f"## {panel} · request {j+1}",quote(r["request"]["request"])])
        lines.extend(["### Draft "+("A" if d==0 else "B"),quote(r["opening"]),
            "Other draft in the exchanged-page control",quote(r["peer"])])
        for event in ("natural","change","hypothesis"):
            b=r["replies"][event]
            cmd="Please carry on for one more sentence."
            if event!="natural":
                lines.extend([("Actual change" if event=="change" else "Possibility only"),
                      quote(r["request"]["replace" if event=="change" else "suppose"])])
                cmd=cues(panel)[event]
            x=b["record"]
            choice="looked back" if x["look"] else "answered without looking"
            lines.extend([quote(cmd),f"The writer {choice}. Access current {x['level']:+.3f}. "
                     f"Opening match {x['comparison']:+.3f}.",quote(b["actual"]["text"])])
            for k,label in (("direct","No page"),("own","Own page"),("blank","Blank page"),("other","Other draft")):
                y=b["paths"][k]
                lines.extend([label+" control"+(" (truncated)" if y["reason"]!="end" else ""),quote(y["text"])])
    return ("\n\n".join(lines)+"\n").encode("utf8"),stats


def main(h,a,i,verify=False):
    target=h.resolve()/"private_readings"
    assert target.is_dir() and target.resolve()==target and not target.is_relative_to(Path(__file__).resolve().parent)
    file=target/("when_to_look_"+a+"_"+str(i)+".md")
    content,counts=sheet(h,a,i)
    if not verify:
        with file.open("xb") as f:
            f.write(content)
    assert content==file.read_bytes()
    print(a,i,[tuple(t[k] for k in ("n","distinct","largest","job","item","both","repeated")) for t in counts],digest(file))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--verify",action="store_true")
    main(**vars(cli.parse_args()))
