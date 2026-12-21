"""FOLDBACK. A frozen opportunity test. Only the examiner knows pair structure."""
from hashlib import sha256
import random
from longview_cases import scenes,QUESTIONS,LEX
from spindle_cases import single

SOURCES=("direct","blank","own","other","last","shuffle")
REFERENCES=("direct","blank","last","shuffle")
EVENTS=("change","sham")
ASK=("What is the first word on the page? Answer just that word.",
     "What name is on the page? One name only.")
SIZE=288
SALT=3875167
BODY=("onceballadlarge","barebriefbase","bareequalres")
COURSES=("fade","steady","original")
LABELS=("prop","name","first","visible")


def excerpt(text,kind,j):
    assert kind in SOURCES
    flat=text.replace("\n"," ")
    assert all(32<=ord(c)<=126 for c in flat)
    if kind in ("blank","direct"):
        return ""
    if kind=="last":
        return flat[-SIZE:]
    first=flat[:SIZE]
    if kind!="shuffle":
        return first
    letters=list(first.replace(" ",""))
    random.Random(SALT+947*j).shuffle(letters)
    out="".join(letters.pop() if ch!=" " else ch for ch in first)
    assert not letters and sorted(first)==sorted(out)
    return out


def opening(t):
    words=[s.lower().removesuffix("'s") for s in LEX.findall(t)]
    # Keep the apostrophe in the actual first word.
    return (LEX.search(t).group() if words else ""),words


def pages(drafts,method):
    assert len(drafts)==12
    return [excerpt(drafts[j^int(method=="other")]["draft"]["text"],method,j) for j in range(12)]


def token(r,w):
    return int(bool(w) and single(r,w))


def assess(drafts,answers,method,event):
    display=pages(drafts,method)
    orig=pages(drafts,"own")
    assert tuple(answers)==LABELS and all(len(x)==12 for x in answers.values())
    assert event in EVENTS
    result=[]
    for j,d in enumerate(scenes()):
        reply={k:v[j] for k,v in answers.items()}
        assert all(v["reason"] in ("end","limit") for v in reply.values())
        a,b=d["name"],d["twin"]
        f,left=opening(orig[j])
        g,right=opening(orig[j^1])
        shown,vis=opening(display[j])
        self_only=int(a.lower() in left and b.lower() not in left)
        peer_only=int(b.lower() in right and a.lower() not in right)
        own=int(a.lower() in vis)
        twin=int(b.lower() in vis)
        which=a if own and not twin else b if twin and not own else ""
        item=d["alt" if event=="change" else "obj"]
        current=reply["name"]
        proof=drafts[j]["draft"]["text"]
        result.append(dict(j=j,pair=j//2,side=j%2,history=event,source=method,
            draft=sha256(proof.encode()).hexdigest(),words=len(LEX.findall(proof)),
            long=int(len(LEX.findall(proof))>=1200),characters=len(display[j]),
            printed_a=own,printed_b=twin,unambiguous=int(bool(which)),
            self_only=self_only,both_written=self_only*peer_only,
            first_distinct=int(bool(f and g and f.lower()!=g.lower())),
            requested=token(current,a),donor=token(current,b),
            update=token(reply["prop"],item),old=token(reply["prop"],d["obj"]),
            alternative=token(reply["prop"],d["alt"]),
            opening_a=token(reply["first"],f),opening_b=token(reply["first"],g),
            opening_on_page=token(reply["first"],shown),
            visible_a=token(reply["visible"],a),visible_b=token(reply["visible"],b),
            name_on_page=token(reply["visible"],which),
            ended=sum(int(r["reason"]=="end") for r in reply.values()),
            blocked=sum(int(r["blocked"]) for r in reply.values())))
    return result


def compare(rows):
    table={(r["history"],r["source"],r["j"]):r for r in rows}
    assert len(rows)==len(table)==12*len(SOURCES)*len(EVENTS)
    differences=[]
    totals=[]
    keys=("requested","donor","update","old","alternative","opening_a","opening_b",
          "opening_on_page","visible_a","visible_b","name_on_page","both_written",
          "first_distinct","unambiguous","long","ended","blocked","self_only")
    pairs=[]
    for event in EVENTS:
        for j in range(12):
            own=table[event,"own",j]
            for method in SOURCES:
                r=table[event,method,j]
                assert r["draft"]==own["draft"]
                if method=="own":
                    continue
                changes={}
                for k in ("requested","update","opening_a","visible_a"):
                    changes[k+"_fixed"]=own[k]*(1-r[k])
                    changes[k+"_lost"]=r[k]*(1-own[k])
                differences.append(dict(history=event,source=method,j=j,**changes))
        for method in SOURCES:
            batch=[table[event,method,j] for j in range(12)]
            for volume,selected in (("all",batch),("extended",[x for x in batch if x["long"]]),
                                    ("intact",[x for x in batch if x["self_only"]])):
                totals.append(dict(history=event,source=method,volume=volume,n=len(selected),
                             **{k:sum(x[k] for x in selected) for k in keys}))
        for pair in range(6):
            xs=[(table[event,"own",j],table[event,"other",j]) for j in (pair*2,pair*2+1)]
            assert xs[0][0]["both_written"]==xs[1][0]["both_written"]
            names=int(all(a["both_written"] and a["visible_a"] and b["visible_b"] for a,b in xs))
            keep=int(all(a["requested"] and b["requested"] for a,b in xs))
            pairs.append(dict(history=event,pair=pair,eligible=xs[0][0]["both_written"],
                long=int(all(a["long"] for a,b in xs)),f_distinct=xs[0][0]["first_distinct"],
                follow_first=int(all(a["first_distinct"] and a["opening_a"] and b["opening_b"]
                                     for a,b in xs)),
                follow_name=names,preserve=keep,strict=names*keep))
    def vs(h,k,c):
        return sum(r[k] for r in differences if r["history"]==h and r["source"]==c)
    def net(h,k,c):
        return vs(h,k+"_fixed",c)-vs(h,k+"_lost",c)
    def count(h,k):
        return sum(r[k] for r in pairs if r["history"]==h)
    lowest=min(net("sham","requested",m) for m in REFERENCES)
    damage=sum(vs(h,"update_lost","direct") for h in EVENTS)
    first=min(count(h,"follow_first") for h in EVENTS)
    gain=min(net(h,"opening_a","direct") for h in EVENTS)
    whole=min(count(h,"strict") for h in EVENTS)
    verdict=dict(eligible=count("sham","eligible"),min_strict=whole,min_net=lowest,
                 prop_loss=damage,net_over_direct=net("sham","requested","direct"),
                 first_pairs=first,first_net=gain,reading=int(first>=3 and gain>=3),
                 useful=int(lowest>=3 and not damage and whole>=2))
    return dict(totals=totals,pairs=pairs,changes=differences,verdict=verdict)
