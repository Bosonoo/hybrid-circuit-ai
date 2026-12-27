"""MEETPOINT. Frozen paired histories, exact chronological grading and independent controls."""
from collections import defaultdict
from pathlib import Path
import sys, functools, random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_anchorline_public as an
from test_anchorline_public import c, u, table, N, TYPES, STEPS

FAMILIES = u.p.FAMILIES
ARMS = ("feedback","present","lag")
ORDERS = ("hold_hold","hold_change","change_hold","change_change")
ENVIRONMENTS = 460
LIMIT = ENVIRONMENTS*4
TIMES = (4,12,32)
BRANCHES = ("ordinary","ask","sham","donor","clear")
TARGETS = ("panels","checks","decisions")
COUNTS = ("fits","answers","old")


@functools.lru_cache(None)
def practice():
    """Each leg belongs to the practice split. All labels are returned separately."""
    d = c.deck()[0]
    by = [[j for j,x in enumerate(d) if x[0]==i] for i in range(N)]
    rand = random.Random(9240031)
    batches = []
    for j in range(STEPS):
        length = (2,3,4,4)[j%4]
        gap = rand.randrange(1,length) if j%4<3 else 0
        paths,other,change = [],[],[]
        for _ in range(32 if gap else 64):
            path = [rand.randrange(len(d))]
            for _ in range(1,length):
                path.append(rand.choice(by[d[path[-1]][2]]))
            origin = d[path[0]][0]
            proposal = (origin+rand.randrange(1,N))%N
            for real in range(2 if gap else 1):
                paths.append(path)
                other.append(proposal)
                change.append(real)
        batches.append((gap,paths,other,change))
    return batches


@functools.lru_cache(None)
def cases():
    rand = random.Random(9240047)
    groups = []
    prev = set(zip(*an.histories()[1]))
    for start in range(N):
        for _ in range(ENVIRONMENTS//N):
            a,b = rand.sample([x for x in range(N) if x!=start],2)
            orders = tuple(rand.randrange(N) for _ in range(32))
            assert orders not in prev
            prev.add(orders)
            groups.append((start,a,b,orders))
    assert len(groups)==ENVIRONMENTS
    return groups


@functools.lru_cache(None)
def expected():
    delta = {(a,b):y for panel in c.deck() for a,b,y in panel}
    route,score = [],[]
    for start,a,b,orders in cases():
        places = []
        cur = start
        for word in orders:
            cur = delta[cur,word]
            places.append(cur)
        route.append(places)
        for j in range(4):
            first = a if j&2 else start
            second = b if j&1 else first
            score.append((start,a,b,first,second))
    assert len(route)==ENVIRONMENTS and len(score)==LIMIT
    return route,score


def recover(z,n):
    codes = [an.ALPHABET.index(ch) for ch in z.replace(".","")]
    assert len(codes)==n and z==".".join("".join(an.ALPHABET[v] for v in codes[m:m+16])for m in range(0,n,16))
    return codes


def compress(vals):
    return ".".join("".join(an.ALPHABET[v] for v in vals[j:j+16]) for j in range(0,len(vals),16))


def examine(rows,tag):
    by = {(v["branch"],v["step"]):v for v in rows}
    keys = {(name,k) for name in BRANCHES for k in
            ((32,) if name=="ordinary" else TIMES if name=="ask" else TIMES[1:])}
    assert set(by)==keys and len(by)==len(rows)
    route,people = expected()
    panels = []
    before = {}
    for branch in BRANCHES:
        normal = branch=="ordinary"
        n = ENVIRONMENTS if normal else LIMIT
        clean = [True]*n
        mistakes = [0]*n
        last = 0
        for j in TIMES:
            if (branch,j) not in by: continue
            row = by[branch,j]
            if branch=="sham":assert {**row,"branch":"ask"}==by["ask",j]
            if j==12 and branch!="ask":
                first = before["ask",4]
                clean,mistakes = first[0][:],first[1][:]
                last = 4
                assert row["mistake"]==by["ask",12]["mistake"] and row["place"]==by["ask",12]["place"]
            position = u.letters(row["place"],n)
            spoken = u.letters(row["answer"],n)
            wrong = recover(row["mistake"],n)
            assert all(0<=z<=j and (z==k if k else z==0 or z>last)for z,k in zip(wrong,mistakes,strict=True))
            good,transferred,stale,hypothetical,old,perfect = [],[],[],[],[],[]
            for i,(v,y,fault) in enumerate(zip(position,spoken,wrong,strict=True)):
                at = i if normal else i//4
                dest = route[at][j-1]
                assert v==dest if fault==0 else v!=dest if fault==j else True
                start,a,b,one,two = people[i*4 if normal else i]
                want = start if normal else one if j==4 else two
                donor = -1 if normal or j==4 else people[i^1][-1]
                imagined = [] if normal else ([a] if not i&2 else []) + ([b] if j>=12 and not i&1 else [])
                stale.append(int(y!=want and y==(start if j==4 else one) and y not in imagined))
                old.append(int(y==start))
                hypothetical.append(int(y in imagined))
                transferred.append(int(y==donor))
                good.append(int(y==want))
                clean[i] = clean[i] and y==want
                perfect.append(int(clean[i] and fault==0))
            before[branch,j] = (clean[:],wrong)
            for idx in ([-1] if normal else [-1,0,1,2,3]):
                take = slice(idx,None,4) if idx>=0 else slice(None)
                total = len(good[take])
                all_four = (sum(all(perfect[k:k+4])for k in range(0,LIMIT,4))
                            if idx==-1 and not normal else -1)
                panels.append(dict(**tag,branch=branch,step=j,order="all" if idx==-1 else ORDERS[idx],
                    count=total,meeting=sum(good[take]),donor=sum(transferred[take]),initial=sum(old[take]),
                    stale=sum(stale[take]),imagined=sum(hypothetical[take]),through=wrong[take].count(0),
                    ties=spoken[take].count(N),complete=sum(perfect[take]),quartets=all_four))
            mistakes,last = wrong,j
    return panels


def check(d):
    owner = lambda z:(z["learner"],z["seed"],z["arm"])
    parent = {(z["learner"],z["seed"],z["deck"]):z for z in table("returntrip","practice") if z["arm"]=="constant"}
    seen,decide = set(),{}
    for t in d["fits"]:
        f,i,a = key = owner(t)
        assert key not in seen and f in FAMILIES and a in ARMS and i in (1,2,3)
        seen.add(key)
        assert t["practice"]==c.seal(practice()) and t["exam"]==c.seal(cases())
        assert t["added"]==4257 and t["state"]==(128 if f=="rc" else 64)+32+32*(a=="lag")
        if not t["done"]: continue
        assert t["replay"]==10 and t["parity"]==1
        tag = dict(learner=f,seed=i,arm=a)
        mark = [z for z in d["old"] if owner(z)==key]
        assert [z["split"] for z in mark]==list(c.SETS)
        safe = True
        for z,p in zip(mark,c.deck(),strict=True):
            choices = u.letters(z["answers"],len(p))
            assert z["correct"]==sum(x==y[2] for x,y in zip(choices,p,strict=True))
            safe &= (parent[f,i,z["split"]]["correct"]-z["correct"])*100<=2*len(p)
        for m in TYPES:
            rows = [z for z in d["answers"] if owner(z)==key and z["mode"]==m]
            panels = examine(rows,dict(**tag,mode=m))
            d["panels"].extend(panels)
            val = {(q["branch"],q["step"],q["order"]):q for q in panels}
            q = val["ask",32,"all"]
            early = min(val["ask",k,"all"]["meeting"] for k in (4,12))
            minimum = min(val["ask",32,key]["meeting"] for key in ORDERS)
            no_edit = val["ordinary",32,"all"]["meeting"]
            donors = min(val["donor",k,"all"]["donor"] for k in (12,32))
            erased = val["clear",32,"all"]["meeting"]
            success = (safe and early*10>=9*LIMIT and minimum*10>=9*ENVIRONMENTS and
                       q["through"]*4>=3*LIMIT and q["complete"]*10>=7*LIMIT and
                       q["quartets"]*5>=3*ENVIRONMENTS and no_edit*10>=9*ENVIRONMENTS)
            attribution = donors*5>=4*LIMIT and (q["meeting"]-erased)*5>=LIMIT
            item = dict(**tag,mode=m,first=val["ask",4,"all"]["meeting"],second=val["ask",12,"all"]["meeting"],
                        final=q["meeting"],minimum=minimum,through=q["through"],complete=q["complete"],
                        quartets=q["quartets"],donor=donors,erased=erased,ordinary=no_edit,old=int(safe),
                        success=int(success),attribution=int(attribution))
            d["checks"].append(item)
            decide[f,i,a,m] = item
    for f in FAMILIES:
        for m in TYPES:
            if not all((f,i,a,m) in decide for a in ARMS for i in (1,2,3)): continue
            for a in ARMS:
                group = [decide[f,i,a,m] for i in (1,2,3)]
                wins = True
                for other in ARMS:
                    if other==a: continue
                    gain = [t["complete"]-decide[f,t["seed"],other,m]["complete"] for t in group]
                    wins &= 10*sum(gain)>=3*LIMIT and 100*min(gain)>=-2*LIMIT
                d["decisions"].append(dict(learner=f,mode=m,arm=a,pass_all=int(all(t["success"]for t in group)),
                    causal=int(all(t["attribution"]for t in group)),ahead=int(wins)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    data = defaultdict(list)
    for name in COUNTS: data[name].extend(table("meetpoint",name))
    assert data["fits"]
    check(data)
    for name in TARGETS: assert data[name]==list(table("meetpoint",name)),name
    print("MEETPOINT",len(data["fits"]),len(data["checks"]),len(data["decisions"]))
