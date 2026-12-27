"""CROSSWEAVE. Serial paired worlds, independently fixed for all candidates."""
from pathlib import Path
import sys,random,itertools,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as data
import brocade_verify as check

PANELS=("assignment","rare")
MODES=("short","interrupted")
LABELS=("opening","holder","aside","edit","place","note","story","return","cancel")
SEED=32834071
N=48


def make(i,panel):
    assert i in (1,2,3)and panel in PANELS
    p,q=(data.PEOPLE,data.SITES)if panel=="assignment"else(data.d.FRESH[0],data.d.FRESH[2])
    r=random.Random(SEED+4957*i+199*PANELS.index(panel))
    jumbled=r.sample(data.ITEMS,len(data.ITEMS))
    result=[]
    for j,a in enumerate(jumbled):
        b=r.choice([t for t in data.ITEMS if t!=a])
        names=r.sample(p,2)
        sites=r.sample(q,3)
        order=r.sample(range(4),4)
        forms=[r.choice(x)for x in (data.OWN,data.OWN,data.MOVED,data.MOVED)]
        wait=r.choice(data.WAIT)
        updates=[r.choice(row)for row in data.CHANGES]
        patch=r.choice(("* moved to the +.","* is now at the +.","* went to the +."))
        small=r.choice(data.CHATS)
        state=r.getstate()
        for swap,real in itertools.product((0,1),repeat=2):
            r.setstate(state)
            left=(a,names[swap],sites[swap])
            right=(b,names[1-swap],sites[1-swap])
            claims=[left,right,(a,names[0],sites[0]),(b,names[1],sites[1])]
            opening=" ".join(data.text(forms[k],claims[k])for k in order)+wait
            proposed=(a,names[swap],sites[2])
            change=updates[real]+data.text(patch,proposed)+" Just listen."
            revised=proposed if real else left
            def want(kind,role):return data.say(r,kind,role)[0]
            lines=(opening,want("holder",left),small[0],change,want("place",revised),
                   want(data.NEWS,revised),want(data.TALE,revised),want("place",right),
                   want(data.CANCEL,revised))
            target=(revised,right)
            result.append((lines,target,small[1],left,swap,real))
    return result


def world(z):
    tokens=set(check.pattern.findall(z))
    return tuple(sorted(tokens.intersection(set(data.PEOPLE+data.SITES+list(data.ITEMS)+
                       data.d.FRESH[0]+data.d.FRESH[2]))))


def certify():
    prior=set()
    seen=set()
    for i in (1,2,3):
        for p in data.PANELS:
            for history,*_ in data.exam(i,p):
                prior.add(world(history[0]))
        for j in range(1,check.STEPS+1):
            for batch in data.train(i,j):
                prior.add(world(batch[0][0]))
    for i in (1,2,3):
        tables=deck(i)
        for key,rows in tables.items():
            assert len(rows)==N
            for j,(lines,roles,greeting,before,swap,real)in enumerate(rows):
                assert all(0<len(check.pattern.findall(t))<=52 for t in lines)
                other=rows[j^1]
                alter=rows[j^2]
                group=rows[j//4*4:j//4*4+4]
                fields=world(lines[0])
                assert fields not in prior and len(fields)==6
                if j%4==0:
                    assert fields not in seen
                    seen.add(fields)
                assert all(world(v[0][0])==fields for v in group)
                assert all(v[0][1:3]+v[0][4:]==lines[1:3]+lines[4:]for v in group)
                assert lines[0]==other[0][0]and lines[3]!=other[0][3]
                assert roles[1]==other[1][1]and roles[0][:2]==other[1][0][:2]
                assert roles[0][2]!=other[1][0][2]
                assert (roles[0]==before)==(not real)
                assert before[1]!=alter[3][1]and before[1]==alter[1][1][1]
                assert (lines[2],greeting)in data.CHATS
                assert all(roles[0][0]in check.pattern.findall(lines[k])for k in (1,4,5,6,8))
                assert roles[1][0]in check.pattern.findall(lines[7])
        print(i,len(seen),data.pin(tables),flush=True)


def deck(i):return {p:make(i,p)for p in PANELS}


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    certify()
