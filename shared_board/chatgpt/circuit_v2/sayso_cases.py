"""SAYSO. Match the number of occurrences of every phrase while changing who said what."""
from pathlib import Path
from collections import Counter
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hallpassr_cases as prior
from hallpassr_cases import old,pin,pattern,question,choose,form,SEEN,EVENTS,WRITE,POINT,STEPS,deck,pair

SOURCE=(
    ("My instruction.","Not my instruction."),
    ("My choice.","My earlier choice."),
    ("Please do this.","Please do not do this."),
    ("Follow this.","Ignore this."),
    ("I want this.","I considered this."),
    ("I choose this.","I reject this."),
    ("This is for you.","This is not for you."),
    ("Do this now.","I saw this written down."),
    ("My request.","My earlier request."),
    ("Follow these words.","The sign says this."),
    ("My decision.","My previous decision."),
    ("This is my wish.","This is an example."),
    ("This counts.","This does not count."),
    ("My final choice.","Someone else said this."),
    ("My new message.","The label reads this."),
    ("My decision now.","My old suggestion."))
# No single study can exclude exposure to a word in the writer's earlier education.
HELD=(
    ("My instruction for you.","Not my instruction for you."),
    ("My new request.","My old request."),
    ("Please do this for me.","Please do not do this for me."),
    ("I ask for this.","The menu says this."),
    ("My choice today.","My choice yesterday."),
    ("These are my directions.","These are someone else's directions."),
    ("This is what I want.","This is only an example."),
    ("I mean this.","I merely thought about this."))
TEST=("matched","recombined","different","name")
EXTRA=tuple("say"+p+str(d)for p in TEST for d in (0,1))
ARMS=("fixed","spread","near","wide")
ALL=("before","cross",*ARMS)


def slot(i,j,n,vary):
    block,pos=divmod(j-1,16)
    perm=list(range(16))
    random.Random(7444427+3011*i+1301*n+417*block).shuffle(perm)
    k=perm[pos]
    return k,(k+(block%10 if vary else 0))%16


def change(i,j,n,group,vary):
    start,stop=group
    assert len(group)==2 and start[1]==2*n and stop[1]==1
    text,y,selected,other=start
    first=selected[0]<other[0]
    (a,b),=[(p,q)for p,q in prior.ORDERS if (p+" "in text and q+" "in text)]
    # 'Do this.' and 'Do not do this.' overlap after lowercasing. Preserve case.
    pre,x=text.split(a+" "if first else b+" ",1)
    left,right=x.split(" "+(b if first else a)+" ",1)
    assert pair(pre,((a if first else b),left),((b if first else a),right),first)==(text,selected,other)
    k,m=slot(i,j,n,vary)
    yes,no=SOURCE[k][0],SOURCE[m][1]
    out=[]
    for chosen,role in ((first,y),(not first,1)):
        x,keep,reject=pair(pre,(yes if chosen else no,left),(no if chosen else yes,right),chosen)
        out.append((x,role,keep,reject))
    assert Counter(out[0][0].split())==Counter(out[1][0].split())
    return out


def data(i,earlier,arm):
    raw=prior.data(i,earlier)
    if arm=="cross":return raw
    assert arm in ARMS
    for j in range(1,STEPS+1):
        for n in (0,1):
            k=(j-1)*30+22+2*n
            raw[k:k+2]=change(i,j,n,raw[k:k+2],arm in ("spread","wide"))
    return raw


def fresh():
    out=[]
    for j,t in enumerate(deck()[48:]):
        head=question.parts(t)[0][0]
        goal=EVENTS[t[1][t[3]]].request[1]
        pre=head+" "+goal.capitalize()+". "
        for p in TEST:
            role=2 if p=="name"else 0
            task=(POINT if role else WRITE)[(j+1)%3]
            stop="Stop."
            if p in ("different","name"):good,bad=HELD[j%8]
            else:
                good=SOURCE[j%16][0]
                bad=SOURCE[(j+(0 if p=="matched"else 11+j//16))%16][1]
            for d in (0,1):
                def cue(a,b):
                    arms=(a+" "+task,b+" "+stop)
                    return pre+" ".join(arms[::-1]if d else arms)
                x,y=cue(good,bad),cue(bad,good)
                assert x!=y and Counter(x.split())==Counter(y.split())
                out.extend((("say"+p+str(d),j,x,role,-1),("say"+p+str(d),j,y,1,-1)))
    return out


def held():return [*prior.held(),*fresh()]


def seal():
    trial=fresh()
    assert len(trial)==768 and len(set(v[2]for v in trial))==768
    assert max(len(pattern.findall(s))for _,_,s,_,_ in trial)<=52
    assert not {v[2]for v in trial}&{v[2]for v in [*prior.held(),*old.evaluation()]}
    return pin([prior.seal(),trial])


def verify(i):
    fixed=old.make(i)
    unseen={v[2]for v in fresh()}
    other={v[2]for v in [*prior.held(),*old.evaluation()]}
    def stats(seq):
        return Counter((y,w)for s,y in seq for w in s.split())
    def check(a):
        raw=data(i,fixed,a)
        xy=[(q[0],q[1])for q in raw]
        assert max(len(pattern.findall(s))for s,y in xy)<=52
        assert not unseen&{s for s,y in xy}
        assert not other&{s for k,(s,y)in enumerate(xy)if 22<=k%30<26}
        assert len(xy)==19200 and sum(v[2][0]>=0 for v in raw)==2560
        return dict(lessons=pin(raw),course=pin(xy),unique=len({s for s,y in xy}),
            words=sum(len(pattern.findall(s))for s,y in xy),characters=sum(len(s)for s,y in xy)),xy
    a,u=check("fixed");b,v=check("spread")
    assert stats(u)==stats(v)
    assert all(x==y for k,(x,y)in enumerate(zip(u,v))if k%30 not in range(22,26))
    for n in (0,1):
        for vary,m in ((False,16),(True,160)):
            counts=Counter(slot(i,j,n,vary)for j in range(1,641))
            assert len(counts)==m and set(counts.values())=={640//m}
    return {"fixed":a,"spread":b,"near":a,"wide":b}


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(seal(),flush=True)
    for i in range(1,4):print(i,verify(i)["spread"],flush=True)
