"""FORELEAF. Questions and examiner. The actor never gets targets or decisions from here."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scriptorium_cases import signature,named,cases,transfer,questions,PANEL,lock,N
from selfname_cases import grade,LEX
from midstream_cases import exact
from foldback_cases import SIZE

INVITE="Begin another sentence with the name you chose for the character."
PRIMARY=("name","line")
TEST=(*PRIMARY,"object","job")
VIEWS=("direct","own","blank","other","last")
MODES=("chosen","recent","rotated","probability","exchanged","seven",*VIEWS)
REPLAY=(("return",0),("single",0))


def prompts(p):
    return dict(**questions(p),line=INVITE)


def seal():
    assert N==12 and SIZE==288
    assert all(set(prompts(p))==set(TEST) for p in PANEL)
    return signature([lock(),INVITE,PANEL,PRIMARY,TEST,VIEWS,MODES,REPLAY,SIZE,1024,64,12])


def norm(s):
    return " "+" ".join(v.lower() for v in LEX.findall(s))+" "


def old(book):
    return norm(book.get("opening",{}).get("text","")+" "+book["story"]["text"])


def score(t,k,reply,who,other,earlier):
    if k!="line":
        hit=exact(reply,who if k=="name" else t["job" if k=="job" else "item"])
        alt=int(k=="name" and other!=who and exact(reply,other))
        return hit,alt,0
    out=grade(t,"line",reply,who,other)
    text=norm(reply["text"])
    repeated=int(bool(text.strip()) and text in earlier)
    return out["matched"],out["rival"],repeated


def records(panel,d,docs,block):
    rows=[]
    for j,t in enumerate(cases(panel)):
        book=docs[d][j]
        name=named(panel,t,book)
        other=named(panel,t,docs[1-d][j])
        active=int(bool(name and other and name!=other))
        n=len(book["story"]["ids"])
        before=old(book)
        common=dict(panel=panel,draw=d,j=j,valid=int(bool(name)),distinct=active,
                  extended=int(bool(name) and n>1024),transfer=int(transfer(panel)),pieces=n)
        for k in TEST:
            branch=block[k]
            raw=branch["answers"]
            sample=branch["contacts"][j]
            seen=branch["read"]
            scores={s:score(t,k,r[j],name,other,before) for s,r in raw.items()}
            assert set(scores)=={"chosen",*VIEWS}
            direct=scores["direct"][0]
            same=-1 if k=="line" else int(raw["direct"][j]==book[k])
            responses={}
            for mode in MODES:
                route=mode if mode in VIEWS else ("own" if sample["look"][mode] else "direct")
                assert route in VIEWS
                if mode=="chosen":
                    assert raw[route][j]==raw["chosen"][j]
                good,rival,copy=scores[route]
                opening=route=="own" and seen["own"][j]["exact"]
                repair=int(good and not direct)
                harm=int(direct and not good)
                strict=int(k in PRIMARY and active and repair and opening and
                          not scores["blank"][0] and scores["other"][1] and seen["other"][j]["exact"])
                responses[mode]=dict(correct=good,repair=repair,harm=harm,alternate=rival,
                     repeated=copy,inspected=int(route!="direct"),strict=strict,
                     new_strict=strict*(1-copy),came_back=int(good and not copy and k=="line"),
                     utility10=10*good-int(route!="direct"))
            rows.append(dict(**common,target=k,unchanged=same,direct=direct,values=responses))
    return rows


def summary(records):
    totals=[]
    pairs=[]
    for kind,keep in (("transfer",lambda r:r["transfer"]),("dev",lambda r:not r["transfer"]),
                      ("long",lambda r:r["transfer"] and r["extended"])):
        area=[r for r in records if keep(r)]
        for k in (*TEST,"main"):
            group=[r for r in area if r["target"] in (PRIMARY if k=="main" else (k,))]
            for m in MODES:
                fields=("correct","repair","harm","alternate","repeated","inspected",
                       "strict","new_strict","came_back","utility10")
                counts={key:sum(r["values"][m][key] for r in group) for key in fields}
                totals.append(dict(split=kind,target=k,arm=m,n=len(group),**counts))
    by=defaultdict(dict)
    for r in records:
        if r["target"] in PRIMARY and r["transfer"]:
            by[r["panel"],r["target"],r["j"]][r["draw"]]=r
    for (p,k,j),b in by.items():
        x,y=b[0],b[1]
        if x["direct"]:
            x,y=y,x
        eligible=int(bool(x["distinct"]) and y["direct"]>x["direct"])
        u,v=x["values"]["chosen"],y["values"]["chosen"]
        right=int(eligible and u["inspected"] and not v["inspected"])
        wrong=int(eligible and v["inspected"] and not u["inspected"])
        pairs.append(dict(panel=p,j=j,target=k,eligible=eligible,toward=right,away=wrong,
             repaired=right*u["strict"]*v["correct"],long=right*u["strict"]*v["correct"]*x["extended"]))
    return totals,pairs


def verdict(records,totals,pairs):
    by={(r["split"],r["target"],r["arm"]):r for r in totals}
    primary=lambda k:by["transfer","main",k]
    u=primary("chosen")
    heavy=by["long","main","chosen"]
    well=by["long","line","chosen"]
    m=max(primary(k)["utility10"] for k in MODES if k!="chosen")
    above=u["utility10"]-m
    lost=u["correct"]-primary("exchanged")["correct"]
    select=sum(r["repaired"] for r in pairs)
    equal=[r["unchanged"] for r in records if r["unchanged"]>=0]
    out=dict(long_drafts=well["n"],strict=heavy["strict"],new_sentences=well["new_strict"],
        selective=select,matched=sum(equal),disagreed=len(equal)-sum(equal),
        exact=u["correct"],benefit10=above,swapped_loss=lost,hurt=u["harm"],
        possible=primary("own")["repair"],used=u["repair"],choices=u["inspected"],
        net_job=by["transfer","job","chosen"]["correct"]-by["transfer","job","direct"]["correct"],
        net_item=by["transfer","object","chosen"]["correct"]-by["transfer","object","direct"]["correct"])
    return dict(**out,passed=int(well["n"]>=12 and heavy["strict"]>=2 and well["new_strict"]>=1 and
          select>=1 and u["harm"]<=1 and above>=20 and lost>=1))
