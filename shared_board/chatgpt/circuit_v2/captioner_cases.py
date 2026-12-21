"""CAPTIONER. A frozen question and evidence comparison at the same pause."""
from collections import defaultdict
from itertools import product
import scriptorium_cases as task
from autograph_course import WHO,OBJECT,JOB
from midstream_cases import clean,exact
from calling_scores import view
from scriptorium_cases import signature,N,PARENTS

PANELS=("carry","return")
MARKS=("name","object","job")
STYLES=("original","practice","common")
COURSES=("prior","early","open")
PAGES=("direct","blank","own","twin","next")
NATURAL=("direct","blank","own")
VERSIONS=(("own","original","direct","original"),("own","original","blank","original"),
          ("direct","practice","direct","original"),("direct","common","direct","original"))
MOVES=("paper","visible","practice","common")
CAP=12


def questions(panel):
    assert panel in PANELS
    q=task.questions(panel)
    return dict(original=tuple(q[k] for k in MARKS),practice=(WHO[0],OBJECT[0],JOB[0]),
       common=tuple("Please tell me just the "+k+"." for k in ("name","object","occupation")))


def seal():
    return signature([task.lock(),PANELS,MARKS,STYLES,COURSES,PAGES,VERSIONS,MOVES,CAP,N,PARENTS,
                  [questions(p) for p in PANELS]])


def source(d,j,page):
    assert 0<=j<N and d in (0,1) and page in PAGES
    if page in ("direct","blank"):
        return None
    return d^int(page=="twin"),(j+int(page=="next"))%N


def opening(openings,d,page):
    assert page!="direct"
    def line(j):
        position=source(d,j,page)
        if position is None:
            return ""
        x,y=position
        return openings[x][y].replace("\n"," ")[:288]
    return [line(j) for j in range(N)]


def terms(panel,books):
    tasks=task.cases(panel)
    return [[(task.named(panel,t,b),t["item"],t["job"]) for t,b in zip(tasks,group,strict=True)]
            for group in books]


def identity(mark):
    return {k:mark[v] for k,v in zip(MARKS,("given_name","given_object","given_job"))}


def grade(panel,books,d,raw):
    """Only the examiner sees the targets, opposite histories or later text."""
    gold=terms(panel,books)
    rows=[]
    for page,style in product(PAGES,STYLES):
        node=raw["views"][page]
        branches=node["forks"][style]
        for j in range(N):
            ans={k:branches[k][j] for k in MARKS}
            location=source(d,j,page)
            true=gold[d][j]
            donor=gold[location[0]][location[1]] if location else ("","","")
            own=books[d][j]["opening"]["text"]
            shown=books[location[0]][location[1]]["opening"]["text"][:288] if location else ""
            correct=view(ans,true,own)
            kinds=identity(correct)
            bits=dict(draw=d,j=j,page=page,style=style,active=raw["active"][j],**correct)
            for ix,k in enumerate(MARKS):
                v,u=true[ix],donor[ix]
                bits[k]=int(kinds[k]==ix+1)
                bits[k+"_other"]=int(bool(v and u and v!=u) and
                        v.casefold() in clean(own[:288]) and u.casefold() in clean(shown))
                bits[k+"_donor"]=bits[k+"_other"]*exact(ans[k],u)
                bits[k+"_unchanged"]=int(v==u and bool(v))*bits[k]
                assert bits[k]==exact(ans[k],v)
            bits["mask_events"]=sum(x["blocked"] for x in ans.values())
            bits["reply"]=signature(ans)
            rows.append(bits)
    return rows


def total(group):
    keys=("name","object","job","job_to_name","repeats_name","triplet","possible","accepted","first",
          "active","mask_events","same_nj","score","available")
    more=[k+"_"+v for k,v in product(MARKS,("other","donor","unchanged"))]
    return dict(n=len(group),**{k:sum(r[k] for r in group) for k in (*keys,*more)})


def compare(after,before):
    assert [(z["draw"],z["j"]) for z in after]==[(z["draw"],z["j"]) for z in before]
    info={}
    for k in (*MARKS,"triplet"):
        delta=[a[k]-b[k] for a,b in zip(after,before,strict=True)]
        info[k+"_plus"]=delta.count(1)
        info[k+"_minus"]=delta.count(-1)
        info[k+"_net"]=sum(delta)
        info[k+"_after"]=sum(x[k] for x in after)
    # Conservative protection counts every spoiled answer even if another was repaired.
    info["hold"]=int(max(info[k+"_minus"] for k in ("name","object"))<=1)
    info["candidate"]=int(info["job_net"]>=4 and info["job_after"]>=12 and
                          info["triplet_after"]>=8 and info["hold"])
    return info


def pair(own,twin):
    assert len(own)==len(twin)==2
    eligible=int(all(a["name_other"] for a in twin))
    answered=eligible*int(all(a["name"] for a in own))
    moved=answered*int(all(a["name_donor"] for a in twin))
    kept=moved*int(all(a["object"]*a["job"] for a in own+twin))
    return dict(eligible=eligible,answered=answered,moved=moved,kept=kept)


def analysis(rows):
    group=defaultdict(list)
    for r in rows:
        group[r["page"],r["style"]].append(r)
    ids=[(d,j) for d in (0,1) for j in range(N)]
    assert len(group)==len(PAGES)*len(STYLES)
    for g in group.values():
        assert [(r["draw"],r["j"]) for r in g]==ids
    split=[]
    for (page,style),g in group.items():
        for status in ("all","active","ended"):
            z=g if status=="all" else [v for v in g if v["active"]==int(status=="active")]
            split.append(dict(page=page,style=style,status=status,**total(z)))
    changes=[]
    for move,(a,b,c,d) in zip(MOVES,VERSIONS,strict=True):
        changes.append(dict(move=move,**compare(group[a,b],group[c,d])))
    # Include all three phrasings, fixed primary on original.
    pairs=[]
    for style in STYLES:
        for j in range(N):
            pieces=[[group[k,style][j+d*N] for d in (0,1)] for k in ("own","twin")]
            pairs.append(dict(style=style,j=j,**pair(*pieces)))
    return dict(summary=split,changes=changes,pairs=pairs)


def decision(tests):
    index={(p,r["move"]):r for p,v in tests.items() for r in v["changes"]}
    def accepts(a):
        row=index["carry",a]
        protected=all(row[k+"_net"]>=-1 for k in ("name","object"))
        return int(protected and index["return",a]["candidate"])
    choices={m:accepts(m) for m in MOVES}
    r=[x for x in tests["return"]["pairs"] if x["style"]=="original"]
    n=sum(x["eligible"] for x in r)
    b=sum(x["kept"] for x in r)
    return dict(**choices,view=choices["paper"]*choices["visible"],phrasing=choices["practice"]*choices["common"],
                eligible=n,moved=sum(x["moved"] for x in r),kept=b,paired=int(n>=4 and 2*b>=n))
