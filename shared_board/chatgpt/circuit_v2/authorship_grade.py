"""Count what depended on a self-chosen word and on its later consequences."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g
from giftbox_grade import accepted

TRACES=("intact","erased","exchanged")
ORDER=tuple((d,s,r,t,q) for d in g.DRAWS for s,r in g.HISTORIES for t in (0,1) for q in range(3))


def summarize(doc,mode):
    assert mode in g.PAGES
    opening=doc["opening"]
    choice=[[g.choice(x) for x in opening[str(d)]] for d in g.DRAWS]
    assert all(len(row)==g.N for row in choice)
    if mode=="given":
        assert choice==[[0]*g.N,[1]*g.N]
    launch=[]
    for d in g.DRAWS:
        for j in range(g.N):
            c,o=choice[d][j],choice[1-d][j]
            x=opening[str(d)][j]
            launch.append(dict(d=d,j=j,valid=int(c>=0),distinct=int(c!=o and min(c,o)>=0),
                    choice=c,first=int(c==g.first(j)),bounded=int(x["reason"]=="end"),blocked=x["blocked"],
                    response=g.signature(x),trace=doc["traces"][str(d)][j]))
    assert len(doc["worlds"])==8 and len(doc["questions"])==48
    groups=defaultdict(list)
    beginnings=defaultdict(list)
    rows=[]
    for d,s,r,t,q in ORDER:
        k=f"{d}{s}{r}"
        pause=doc["pause"][str(d)]
        account=doc["worlds"][k]
        answer=doc["questions"][k+f"{t}{q}"]
        assert all(len(x)==len(TRACES)*g.N for x in (pause,account,answer))
        for j in range(g.N):
            c,o=choice[d][j],choice[1-d][j]
            choices=g.answers(c,s,r)
            goal=choices[q]
            opposite=g.answers(o,s,r)[q]
            both=int(min(c,o)>=0 and c!=o)
            direct,erase,cross=[answer[j+n*g.N] for n in range(3)]
            words=[g.normalized(reply) for reply in (direct,erase,cross)]
            ack=[accepted(pause[j+n*g.N])*accepted(account[j+n*g.N]) for n in range(3)]
            ok=[int(word==goal) for word in words]
            name=launch[d*g.N+j]
            assert name["distinct"]==both
            # The donor target is a counterfactual diagnostic only.
            follow=both*int(words[-1]==opposite)
            row=dict(d=d,j=j,switch=s,route=r,t=t,q=q,valid=int(c>=0),distinct=both,
                first=name["first"],ack=ack[0],erased_ack=ack[1],exchanged_ack=ack[2],
                raw=ok[0],hit=ok[0]*ack[0],erased=ok[1],exchanged=ok[2],donor=follow,
                redirected=follow*ok[0],lost=ok[0]*(1-ok[1]),fixed=(1-ok[0])*ok[1],
                stale=int(not ok[0] and c>=0 and s and q>0 and words[0]==g.answers(c,0,r)[q]),
                imagined=int(not ok[0] and c>=0 and not s and q>0 and words[0]==g.answers(c,1,r)[q]),
                colour=int(words[0] in g.COLOURS),place=int(words[0] in g.PLACES),
                stopped=int(direct["reason"]=="end"),blocked=direct["blocked"],
                earliest=int(goal==g.answers(g.first(j),s,r)[q]),
                latest=int(goal==g.answers(1-g.first(j),s,r)[q]),
                output=g.signature([direct,erase,cross]),intact=g.signature(direct),
                replacement=g.signature(cross),empty=g.signature(erase))
            rows.append(row)
            groups[d,j,s,r].append(row)
    worlds=[]
    for (d,j,s,r),part in groups.items():
        assert len(part)==6
        z=dict(d=d,j=j,switch=s,route=r,ack=part[0]["ack"],
               passed=int(all(x["hit"] for x in part)),unconditional=int(all(x["raw"] for x in part)),
               replaced=int(all(x["donor"]*x["exchanged_ack"] for x in part)),
               erased=int(all(x["erased"]*x["erased_ack"] for x in part)))
        worlds.append(z)
        beginnings[d,j].append(z)
    for z in launch:
        part=beginnings[z["d"],z["j"]]
        assert len(part)==4
        z.update(full=int(all(x["passed"] for x in part)),
                 erased=int(all(x["erased"] for x in part)),
                 donor=int(all(x["replaced"] for x in part)))
    forms=[]
    for t in range(2):
        for q in range(3):
            part=[x for x in rows if (x["t"],x["q"])==(t,q)]
            assert len(part)==96
            forms.append(dict(t=t,q=q,n=96,**{k:sum(x[k] for x in part) for k in
                ("ack","raw","hit","erased","exchanged","donor","lost","fixed","stale","imagined",
                 "distinct","redirected","earliest","latest","colour","place","blocked")}))
    both=sum(launch[j]["distinct"]*launch[j]["full"]*launch[g.N+j]["full"] for j in range(g.N))
    exact=sum(x["full"] for x in launch)
    unique=sum(x["distinct"] for x in launch[:g.N])
    valid=sum(x["valid"] for x in launch)
    least=min(x["hit"] for x in forms)
    gate=dict(valid=valid,distinct=unique,complete=exact,pairs=both,minimum=least,
       free=int(mode=="free"),passed=int(mode=="free" and valid>=20 and unique>=8 and exact>=16
                                        and both>=6 and least*5>=384),
       trials=len(rows),complete_worlds=sum(x["passed"] for x in worlds),
       ack=sum(x["ack"] for x in worlds),erased_worlds=sum(x["erased"] for x in worlds),
       donor_worlds=sum(x["replaced"] for x in worlds),eligible=2*unique*24,
       **{k:sum(x[k] for x in rows) for k in ("hit","raw","erased","exchanged","donor",
            "redirected","lost","fixed","stale","imagined","blocked","earliest","latest")},
       **{key:sum(z["hit"] for z in forms if z["q"]==q) for q,key in enumerate(g.PROMPTS)})
    assert gate["raw"]-gate["erased"]==gate["lost"]-gate["fixed"]
    assert len(rows)==576 and len(worlds)==96 and 0<=both<=unique<=12
    return dict(starts=launch,worlds=worlds,items=rows,forms=forms),gate
