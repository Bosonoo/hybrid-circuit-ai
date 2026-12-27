"""BYSTANDER. Error identities from existing compact KINSHIP results only."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kinship_scores as k
from kinship_scores import report,z,c


def contact(groups):
    neighbours=defaultdict(set)
    for batch in groups:
        for (x,y),pair in batch:
            neighbours[x].add(y)
            neighbours[y].add(x)
    return neighbours


def summarize(i,a,g,codes):
    deck=z.make(i)
    xy=k.reference(i,a,g,deck)["independent"]
    friends=contact(deck[g])
    group=contact([[(pair,0)for pair in z.plan(i)[1][4]]])
    degree=4 if g=="mixed" else 2
    assert len(xy)==len(codes)==3888
    assert all(len(friends[j])==degree and len(group[j])==2 and not friends[j]&group[j]for j in range(9))
    totals=[]
    cells=[]
    for fmt,label in enumerate(("short","event")):
        n=Counter()
        voter=Counter()
        by=Counter()
        for j in range(fmt,len(xy),2):
            x,y=xy[j]
            guess=c.unpack(codes[j])[0]
            owner=y[0]
            rival,=[v for v in x[::2][:2]if v!=owner]
            alt,=group[owner]-{rival}
            assert rival in group[owner]and owner not in friends[rival]
            n["trials"]+=1
            if guess==33:n["tie"]+=1
            if guess==owner:n["right"]+=1;continue
            if guess==rival:n["wrong_visible"]+=1;continue
            if guess>=9:n["invalid"]+=1;continue
            assert guess not in (owner,rival)
            swapped,target=xy[j^8]
            assert x[:4]==swapped[2:4]+swapped[:2]and target==y
            assert xy[j^1][0][:-1]==x[:-1]
            n["missing"]+=1
            n["near_rival"]+=guess in friends[rival]
            n["near_owner"]+=guess in friends[owner]
            n["shared"]+=guess in friends[rival]&friends[owner]
            n["same_role"]+=guess==c.unpack(codes[j^1])[0]
            n["same_reversed"]+=guess==c.unpack(codes[j^8])[0]
            n["correct_reversed"]+=owner==c.unpack(codes[j^8])[0]
            n["first"]+=x[0]==owner
            if guess!=alt:
                n["eligible"]+=1
                n["true_only"]+=guess in friends[rival]and guess not in friends[alt]
                n["other_only"]+=guess in friends[alt]and guess not in friends[rival]
                n["matching"]+=guess in friends[rival]
                n["exchanged"]+=guess in friends[alt]
            voter[guess]+=1
            by[owner,rival,guess]+=1
        assert n["trials"]==sum(n[j]for j in ("right","wrong_visible","invalid","missing"))
        assert n["matching"]-n["exchanged"]==n["true_only"]-n["other_only"]
        def ratio(num,den):
            return round(num/den,7)if den else ""
        tag=dict(seed=i,arm=a,course=g,version=label)
        for (u,v,w),total in sorted(by.items()):
            cells.append(dict(**tag,owner=u,rival=v,wrong=w,count=total,rival_known=int(w in friends[v]),
                  owner_known=int(w in friends[u])))
        fields=("trials right wrong_visible invalid tie missing near_rival near_owner shared same_role "
                "same_reversed correct_reversed first eligible true_only other_only matching exchanged")
        denom=n["missing"]
        estimate=(n["near_rival"]/denom-degree/7)if denom else None
        totals.append(dict(**tag,**{v:n[v]for v in fields.split()},neighbours=degree,
           chance=ratio(degree,7),rival_rate=ratio(n["near_rival"],denom),owner_rate=ratio(n["near_owner"],denom),
           difference=round(estimate,7)if denom else "",alternative=ratio(n["matching"]-n["exchanged"],n["eligible"]),
           voters=len(voter),largest=max(voter.values(),default=0),
           test=int(estimate>=.2)if g=="islands"and denom>=100 else -1))
    return totals,cells


def derive():
    d=defaultdict(list)
    for q in k.read("batches"):
        if q["panel"]!="independent":continue
        tag=int(q["seed"]),q["arm"],q["course"]
        assert len(d[tag])==int(q["group"])*16
        d[tag].extend([int(q["u"+str(j)])for j in range(16)])
    panels={(int(q["seed"]),q["arm"],q["course"]):q for q in k.read("panels")if q["split"]=="independent"}
    assert panels.keys()==d.keys()and d
    totals=[]
    cells=[]
    for key,codes in sorted(d.items()):
        two,block=summarize(*key,codes)
        for row in two:
            assert int(panels[key][row["version"]+"_absent"])==row["missing"]
            assert sum(v["count"]for v in block if v["version"]==row["version"])==row["missing"]
        totals.extend(two)
        cells.extend(block)
    return dict(totals=totals,cells=cells)


def test():
    g="islands"
    graph=z.make(1)
    examples=k.reference(1,"rc",g,graph)["independent"]
    code=[c.serial(y)for x,y in examples]
    counts,cases=summarize(1,"rc",g,code)
    assert not cases and all(v["missing"]==0 and v["rival_rate"]=="" and v["test"]==-1 for v in counts)
    friends=contact(graph[g])
    for j,(x,y)in enumerate(examples):
        rival,=[v for v in x[:4:2]if v!=y[0]]
        code[j]=c.serial((min(friends[rival]),*y[1:]))
    counts,cases=summarize(1,"rc",g,code)
    assert all(v["missing"]==v["same_role"]==v["near_rival"]==1944 and v["test"]==1 for v in counts)
    print("BYSTANDER known answers and rival replacements checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    start=time.monotonic()
    test()
    if sys.argv[1:]!=["check"]:
        k.test()
        assert sys.argv[1:]in (["write"],["test"])
        for field,items in derive().items():
            if sys.argv[1]=="write":
                for j in range(0,len(items),400):
                    report.output(f"bystander_{field}_{1+j//400:03d}.csv",items[j:j+400])
            from test_carriage_public import rows
            assert [{f:str(v)for f,v in old.items()}for old in items]==rows(field,"bystander")
        print("BYSTANDER verified")
    assert time.monotonic()-start<300
