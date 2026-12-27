"""WORDSPOT. Reader decisions fixed without intervention labels or choice target."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordspot_mask import letters,pin,rows,buckets
from report import output
ORDER="ccb9fdcf2b9fb2edc80336b1e0eccb184567b7fdde497efb1d674dd9bce130be"
# First character is the displayed option, x none, u unclear, m multiple.
# Next, an identifiable use by that actor, then a plausible solution to the need.
READING="""
110 300 211 111 310 x00 x10 x10 x00 111 x00 x10 210 x10 x00 300 x00 x00
110 210 311 111 111 111 111 111 311 311 x10 x00 200 x00 211 311 111 211
x10 x00 311 111 311 x10 111 211 x00 x10 x10 x00 x10 x00 211 310 310 111
111 x00 x10 210 u10 110 x00 200 111 x00 200 310 x10 111 x00 x00 100 300
x00 211 x00 211 311 210 111 311 211 210 211 x00 x10 211 x10 x00 x00 x10
111 x10 u10 310 111 x00 310 110 111 x00 110 311 x10 111 x00 311 311 211
x10 111 311 311 x00 310 x00 x00 311 110 211 300 x10 210 u10 x00 m10 210
210 111 311 x00 310 x10 x10 x00 x00 110 311 x00 x10 310 210 211 111 210
""".split()
KEY="wordspotread"


def material(home):
    sig,deck,pairs=letters(home)
    assert sig==ORDER and len(deck)==len(READING)==144
    cards=[]
    index={}
    for j,((k,h),vote)in enumerate(zip(deck,READING,strict=True),1):
        a,b,c=vote
        assert a in "123xum"and b in "01"and c in "01"and b>=c
        select=h["order"][int(a)-1]if a.isdigit()else -1
        assert not int(c)or select>=0
        index[k]=j
        cards.append(dict(j=j,stamp=k,description=pin([h["setup"],h["options"]]),rating="v"+vote,
                     option="p"+"".join(str(x)for x in h["order"]),topic=select,use=int(b),resolved=int(c)))
    return cards,[dict(seed=q["seed"],arm=q["arm"],j=q["j"],branch=q["branch"],story=q["story"],
                       card=index.get(h,0))for q,h in pairs]


def count(cards,join):
    assert len(cards)==len(READING)==144 and len(join)==432
    assert {q["card"]for q in join}==set(range(145))
    assert [q["j"]for q in cards]==list(range(1,145))
    for r,v in zip(cards,READING,strict=True):
        assert r["rating"]=="v"+v and sorted(r["option"][1:])==list("012")
        assert r["topic"]==(int(r["option"][int(v[0])])if v[0].isdigit()else -1)
        assert (r["use"],r["resolved"])==(int(v[1]),int(v[2]))
    earlier=buckets([v for v in rows("items","wordspotlive")if v["group"]=="change"],"seed","arm","j","branch")
    cases=[]
    results=[]
    same={}
    for k,x in enumerate(join):
        i,a,j,b=[x[t]for t in ("seed","arm","j","branch")]
        q,=earlier[i,a,j,b]
        y,=earlier[i,a,j,"change"+str(1-int(b[-1]))]
        assert q["story"]==x["story"]and y["target"]!=q["target"]
        assert same.setdefault((j,q["story"]),x["card"])==x["card"]
        has=int(x["card"]!=0)
        assert has or not(q["facts"]or a=="evidence")
        page=cards[x["card"]-1]if has else None
        z=page["topic"]if page else -2
        chosen=int(z==q["target"])
        solved=int(chosen and page["resolved"])
        valid=int(q["ready"]and not q["open_bad"]and q["plausible_form"]and not q["story_bad"])
        good=solved*q["facts"]*valid
        cases.append(dict(**x,target=q["target"],identified=z,facts=q["facts"],prior=q["problem"],seen=has,
                   requested=chosen,rejected=int(z==y["target"]),third=int(z>=0 and z not in (q["target"],y["target"])),
                   uncertain=int(z==-1),correct_action=int(chosen and page["use"]),resolved=solved,
                   joint=chosen*q["facts"],fixed=int(chosen and not q["problem"]),spoiled=int(has and not chosen and q["problem"]),
                   accepted=good,complete=int(good and q["later"]and not q["next_bad"])))
    pairs=[]
    for (i,a,j),both in buckets(cases,"seed","arm","j").items():
        u,v=both
        assert {u["branch"],v["branch"]}=={"change0","change1"}
        pairs.append(dict(seed=i,arm=a,j=j,seen=u["seen"]*v["seen"],same=int(u["story"]==v["story"]),
                        **{k:u[k]*v[k]for k in ("facts","prior","requested","resolved","joint","accepted","complete")}))
    for (i,a),x in buckets(cases,"seed","arm").items():
        g=[v for v in pairs if (v["seed"],v["arm"])==(i,a)]
        assert len(g)==24 and len(x)==48
        assert all(not v["joint"]or not v["same"]for v in g)
        whole=[v for v in g if v["facts"]]
        seen=sum(y["seen"]for y in x)
        assert seen==sum(sum(y[k]for k in ("requested","rejected","third","uncertain"))for y in x)
        results.append(dict(seed=i,arm=a,read=seen,all_facts=len(whole),same=sum(v["same"]for v in whole),
                    identical_purpose=sum(1 for v in whole if len({r["identified"]for r in x if r["j"]==v["j"]})==1
                        and any(r["identified"]>=0 for r in x if r["j"]==v["j"])),
                    **{k:sum(y[k]for y in x if y["seen"])for k in ("facts","requested","prior","rejected","third","uncertain",
                          "correct_action","resolved","joint","accepted","complete","fixed","spoiled")},
                    **{k+"_pairs":sum(y[k]for y in whole)for k in ("prior","requested","resolved","accepted","complete")}))
    return dict(cases=cases,pairs=pairs,summary=results)


def main():
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:
        cards,join=material(Path(sys.argv[1]))
        table=dict(cards=cards,index=join,**count(cards,join))
        if sys.argv[2:]==["save"]:
            for k,d in table.items():output(KEY+"_"+k+"_001.csv",d)
        for k,v in table.items():assert list(rows(k,KEY))==v,k
    t=count(list(rows("cards",KEY)),list(rows("index",KEY)))
    for k,v in t.items():assert list(rows(k,KEY))==v,k
    for r in t["summary"]:
        if r["arm"]=="evidence":print(r)


if __name__=="__main__":main()
