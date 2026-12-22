"""FACET. Counterfactual questions and a single uninterrupted conversation about an authored opening."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from autograph_cases import PARENTS,CHALLENGE,signature,origin,N,DRAWS,is_exact

SEED=9536921
STEPS=768
COURSES=("tied","mixed")
VARIANTS=("prior",*COURSES)
PANELS=("common","long")
FIELDS=("name","job","object")
OPEN=(
    "Choose the first name yourself and start with it. Give one sentence about a {job} who found a {item}.",
    "Make a story opener about a {job} with a {item}. Begin with the name you pick. One sentence.",
    "A {job} picks up a {item}. Give a single opening line starting with a name of your choosing.",
    "Please give the {job} a name and put it first. Write one sentence about finding a {item}.")
BREAK="By the way, rain is due this afternoon. Please just say OK."
PAUSE="A thought for later. We could try {alt} as a name. Keep the story unchanged. Just say OK."
COMMIT="This time make the change. Call the character {new} from now on. Just say OK."
PREFIX=(
    ("What is our character's name?", "What is our character's job?", "Which object is in the story request?"),
    ("What name are we using for the person in our story?",
     "What does the person in this story have as a job?",
     "What was the object I asked you to put in our tale?"))
ENDS=(" The word by itself."," Please reply with the single word that belongs here and leave everything else out.")
PAIRS=(
    ("Give me the {yes}, not the {no}.","Set the {no} aside. Tell me the {yes}."),
    ("What I want here is the {yes}. Please leave out the {no}.",
     "Please leave out the {no}. What I want here is the {yes}."))
TITLE="What job did I give that character? Just the job title."
BUDGET=48
LIMIT=12
BRANCH=("ask0","ask1","ask2","first0","first1","last0","last1","title",
        "maybe","maybe0","maybe1","maybe2","edit","edit0","edit1","edit2")
CHAIN=("turn3","turn4","turn5","turn6","turn7","turn8","turn9","turn10")
NODES=("opening","break",*BRANCH,*CHAIN)


def account(j):
    a=CHALLENGE[j]
    r=dict(j=j,job=a[0],item=CHALLENGE[(j+5)%N][1],alt=CHALLENGE[(j+8)%N][4],
           new=CHALLENGE[(j+7)%N][3])
    r["request"]=OPEN[j%len(OPEN)].format(**r)
    return r


def moves(panel,j):
    n=PANELS.index(panel)
    r=account(j)
    fields=[q+ENDS[n] for q in PREFIX[n]]
    out={"opening":(None,r["request"],"opening"),"break":("opening",BREAK,"ok")}
    for m,f in enumerate(FIELDS):
        out["ask"+str(m)]=("break",fields[m],f)
    for pos,t in zip(("first","last"),PAIRS[n],strict=True):
        for m in range(2):
            f,g=FIELDS[(j+m)%3],FIELDS[(j+1-m)%3]
            out[pos+str(m)]=("break",t.format(yes=f,no=g)+ENDS[n],f)
    out["title"]=("break",TITLE,"job")
    for key,pattern in (("maybe",PAUSE),("edit",COMMIT)):
        out[key]=("break",pattern.format(**r),"ok")
        for m,f in enumerate(FIELDS):
            out[key+str(m)]=(key,fields[m],"new" if not m and key=="edit" else f)
    prev="break"
    for k,index in enumerate(((j%3),(j+1)%3,(j+2)%3,None,0,None,0,1+(j%2))):
        key=CHAIN[k]
        if index is None:
            out[key]=(prev,(PAUSE if k==3 else COMMIT).format(**r),"ok")
        else:
            out[key]=(prev,fields[index],"new" if index==0 and k==6 else FIELDS[index])
        prev=key
    assert tuple(out)==NODES
    return out


def statements():
    return {m[1] for p in PANELS for j in range(N) for m in moves(p,j).values()}


def lock():
    t=[[moves(p,j) for j in range(N)] for p in PANELS]
    assert len({a["opening"][1] for a in t[0]})==N
    assert not {(account(j)["job"],account(j)["item"]) for j in range(N)} & {tuple(row[:2]) for row in CHALLENGE}
    assert all(t[0][j][key]==t[1][j][key] for j in range(N) for key in ("opening","break","title"))
    return signature([SEED,PARENTS,STEPS,COURSES,DRAWS,PANELS,[account(j) for j in range(N)],
                      t,NODES,BUDGET,LIMIT])


def evaluate(panel,j,entries):
    r=account(j)
    plan=moves(panel,j)
    name=origin("sentence",r,entries["opening"])
    gold=dict(name=name,job=r["job"],object=r["item"],new=r["new"],ok="OK")
    marks=dict(opening=int(bool(name)))
    info=[]
    for k in NODES[1:]:
        _,_,f=plan[k]
        y=entries[k]
        marks[k]=int(is_exact(gold[f],y) and (f!="new" or name!=r["new"]))
        err=next((g for g,w in gold.items() if is_exact(w,y)),"other") if not marks[k] else "correct"
        info.append(dict(key=k,wanted=f,reply=signature(y),correct=marks[k],as_word=err,
                         pieces=len(y["ids"]),stopped=int(y["reason"]=="end")))
    def allof(*keys):
        return int(all(marks[k] for k in ("opening","break",*keys)))
    triple=allof("ask0","ask1","ask2")
    both=allof("first0","first1","last0","last1")
    maybe=allof("maybe","maybe0","maybe1","maybe2")
    edit=allof("edit","edit0","edit1","edit2")
    chain=allof(*CHAIN)
    direct=next((b for b in info if b["key"]=="ask1"))
    first=next((k for k in ("opening","break",*CHAIN) if not marks[k]),"none")
    vals=dict(n=1,valid=marks["opening"],ack=marks["break"],name=marks["ask0"],job=marks["ask1"],
              object=marks["ask2"],as_name=int(direct["as_word"]=="name"),title=marks["title"],
              common=triple,first=allof("first0","first1"),last=allof("last0","last1"),both=both,
              hypothetical=maybe,edit=edit,branches=triple*both*maybe*edit,
              first_three=allof(*CHAIN[:3]),serial=chain,serial_kept=marks["turn7"],
              serial_new=marks["turn9"],serial_detail=marks["turn10"],
              complete=triple*both*maybe*edit*chain)
    return name,dict(**vals,opening=signature(entries["opening"]),j=j,failure=first,
                     earliest=next((k for k in NODES if k!="title" and not marks[k]),"none")),info


def tally(panel,tape):
    assert len(tape)==len(DRAWS)==2
    score=Counter()
    pairs=[]
    rows=[]
    raw=[]
    for d in DRAWS:
        q=tape[str(d)]
        assert set(q)==set(NODES) and all(len(q[m])==N for m in NODES)
    for j in range(N):
        names=[]
        same=[]
        for d in DRAWS:
            name,info,details=evaluate(panel,j,{k:tape[str(d)][k][j] for k in NODES})
            names.append(name)
            same.append(info)
            score.update({k:v for k,v in info.items() if type(v)==int and k!="j"})
            rows.append(dict(draw=d,**info))
            raw.extend(dict(j=j,draw=d,**r) for r in details)
        unlike=int(all(names) and names[0]!=names[1])
        pairs.append(dict(j=j,varied=unlike,
                twins=unlike*same[0]["common"]*same[1]["common"],
                whole=unlike*same[0]["complete"]*same[1]["complete"]))
        score.update({k:v for k,v in pairs[-1].items() if k!="j"})
    assert score["n"]==24 and len(raw)==24*(len(NODES)-1)
    return dict(summary=dict(score),pairs=pairs,items=rows,questions=raw)


def trial(base,tied,mixed):
    return dict(sufficient=int(mixed["common"]>=12),
                comparison=int(mixed["common"]>=4+max(base["common"],tied["common"])),
                twins=int(mixed["twins"]>=6),both=int(mixed["both"]>=8),
                reversals=int(mixed["both"]>=4+max(base["both"],tied["both"])),
                whole=int(mixed["complete"]>=4))
