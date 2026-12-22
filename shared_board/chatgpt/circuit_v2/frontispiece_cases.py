"""FRONTISPIECE. Held questions and a separate examiner of the writer's output."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backdrop_scores import examine,source
from midstream_cases import exact
from limelight_cases import signature,TASKS,ask
from scriptorium_cases import cases,named
from foreleaf_cases import N
from flyleaf_cell import LIMIT

MODES=("timely","local","prior")
PANELS=("single","return")
FIELDS=("name","item","place","ending")
ADDITIONAL=("place","ending")
PATHS=("chosen","denied","own","blank","other")
SHORT=("chosen","own")


def questions(role):
    return [ask(role,j,True) for j in range(N)]


def answer(v,t,b):
    n=named(v,t,b)
    _,choices=examine(v,b,t)
    return dict(name=n or "",place=choices["place"],ending=choices["ending"],item=t["item"])


def targets(v,docs):
    return [[answer(v,t,x) for t,x in zip(cases(v),d,strict=True)] for d in docs]


def mark(text,want,rival,person):
    ok=exact(text,want)
    diff=int(bool(want and rival and want!=rival))
    return dict(ok=ok,alt=diff*exact(text,rival),returned_name=int(bool(person and want!=person)
               and exact(text,person)),stopped=int(text["reason"]=="end"),word=signature(text))


def score(cases):
    assert len(cases)==48
    index={(z["panel"],z["draw"],z["j"]):z for z in cases}
    assert len(index)==48
    for x in index.values():
        y=index[x["panel"],1-x["draw"],x["j"]]
        assert y["different"]==x["different"] and x["question"]==y["question"]
        assert x["strong"]<=x["repaired"]<=x["selected"]<=x["eligible"]
    def double(k):
        return sum(index[v,0,j][k]*index[v,1,j][k] for v in PANELS for j in range(N))
    fields="eligible different look effort direct granted blank selected partner repaired spoiled strong raw trial available strongest fresh lost_forced extra_forced local given_local prior given_prior"
    z={k:sum(x[k] for x in cases) for k in fields.split()}
    assert z["different"]==double("different")*2 and z["selected"]==z["direct"]+z["repaired"]-z["spoiled"]
    z.update(n=len(cases),both=double("strong"),net10=10*(z["selected"]-z["direct"])-z["look"],
             forced10=10*(z["granted"]-z["direct"])-len(cases))
    return z


def decide(z,retained):
    return int(retained and z["eligible"]>=12 and z["different"]>=8 and
               10*z["selected"]>=7*z["eligible"] and z["repaired"]-z["spoiled"]>=4
               and z["strong"]>=2 and z["spoiled"]<=1 and z["both"]>=2 and
               z["selected"]>=max(z["local"],z["prior"])+2)


def aggregate(rows):
    result={k:score([x for x in rows if x["task"]==k]) for k in FIELDS}
    z=result["name"]
    retained=int(z["selected"]+2>=max(z["local"],z["prior"]))
    return dict(summary=result,retained=retained,met={k:decide(result[k],retained) for k in ADDITIONAL})


def seal():
    assert N==12 and LIMIT==12 and set(FIELDS)==set(TASKS)
    for j in range(12):
        assert len({questions(k)[j] for k in TASKS})==4
    return signature([{k:questions(k) for k in FIELDS},MODES,PATHS,SHORT,PANELS,FIELDS,ADDITIONAL])
