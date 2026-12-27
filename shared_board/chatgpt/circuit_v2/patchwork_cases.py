"""PATCHWORK. Counterbalanced placement of the same added exchange in an existing visit."""
from pathlib import Path
from collections import Counter
import sys,random,re,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_lines as text
import brocade_cases as c
import brocade_verify as base
from blueleaf_cases import dataset
from brocade_cases import pin
from brocade_verify import STEPS,Lexicon

START=629807
TASKS=("chat","copy","choose","able","side")
WORD="word"
OLD_DIALOGUE=set(c.CHATS)
SETS=("new","fresh")
ARMS=("late","mixed")
N=8
EXTRA=5


def yes(x,q):
    assert base.pattern.findall(q).count(x)==1
    return (q,"~",WORD,(x,"",""),())


def pair(r,kind,talk=-1,rare=False,phrasing=False):
    # One word from the prompt can be recovered by the existing input contact.
    # All polarity and role choices below are practice targets only.
    v=int(phrasing)
    words,names=(c.d.FRESH[1],c.d.FRESH[0])if rare else(c.d.q.THINGS,c.PEOPLE)
    x,y=r.sample(words,2)
    if kind in ("copy","chat"):
        if kind=="copy":
            a=r.choice(text.COPY[v]).format(x=x)
            first=yes(x,a)
        else:
            val,seen,novel=text.DIALOGUE[talk if talk>=0 else r.randrange(len(text.DIALOGUE))]
            a=r.choice((seen,novel)[v])
            first=(a,val,c.DIALOGUE,(),())
        second=(a+r.choice(text.SILENT[v]),"",c.CANCEL,(),())
    elif kind in ("choose","side"):
        phrase=r.choice((text.PICK if kind=="choose"else text.DOUBLE)[v])
        choices=[yes(t,phrase[0].format(x=x,y=y,s=phrase[k],p=phrase[k]))for k,t in enumerate((x,y),1)]
        first,second=choices
    else:
        assert kind=="able"
        a,b=r.sample(names,2)
        good,bad,ask=r.choice((text.ABILITY,text.ALT)[v])
        left,right=good.format(x=x),bad.format(x=x)
        intro=r.choice(("",ask.format(x=x)+" "))
        end=" "+ask.format(x=x)if not intro else ""
        join=r.choice((" but ",". ",", and "))
        closing=end+r.choice(text.SAY[v])
        def line(one,two):return intro+a+" "+one+join+b+" "+two+"."+closing
        first=yes(a,line(left,right))
        second=yes(b,line(right,left))
    assert first[0]!=second[0]
    return (second,first)if r.randrange(2)else (first,second)


def entries(i,j):
    r=random.Random(START+21211*i+419*j)
    rows=c.train(i,j)
    for k in range(4):
        # Balance positions over each of the four previous lesson types.
        task=TASKS[(4*(j-1)+k)%5]
        a=pair(r,task)
        n=len(rows[2*k])
        assert len(rows[2*k+1])==n
        case=((j-1)//5+k)%4
        at=(0,0,r.randrange(1,n),n)[case]
        for extra,original in zip(a,rows[2*k:2*k+2],strict=True):
            yield extra,original,task,at


def train(i,j,arm):
    assert arm in ARMS
    return [(*history,extra) if arm=="late"else (*history[:at],extra,*history[at:])
           for extra,history,task,at in entries(i,j)]


def test(i):
    deck={}
    for k,p in enumerate(SETS):
        # Same held wording but different word inventories. All 12 chat
        # goals repeat. Treat them as one panel when making a claim.
        r=random.Random(864169+1039*i)
        pieces=[]
        for task in TASKS:
            local=set()
            for j in range(12):
                for _ in range(100):
                    z=pair(r,task,j,bool(k),True)
                    signature=frozenset(q[0]for q in z)
                    if local.isdisjoint(signature):break
                else:raise ValueError(task)
                local.update(signature)
                pieces+= [(task,x[0],c.text(x[1],x[3])if x[3]else x[1])for x in z]
        deck[p]=pieces
    return deck


def course(i,home=None):
    lex=Lexicon(home,i)if home else None
    held=test(i)
    blocked={s for group in held.values()for task,s,_ in group}
    blocked|={s for v in dataset()for s,answer in v["turns"]}
    bodies=[hashlib.sha256(),hashlib.sha256()]
    coded=[hashlib.sha256(),hashlib.sha256()]
    position=Counter()
    counts=Counter()
    full_count=0
    max_length=0
    for j in range(1,STEPS+1):
        a,b=(train(i,j,v)for v in ARMS)
        assert len(a)==len(b)==8
        for chain in (a,b):
            bodies[chain is b].update(pin(chain).encode())
        for before,after,(step,original,task,at) in zip(a,b,entries(i,j),strict=True):
            counts[task]+=1
            position["first" if at==0 else "last"if at==len(original)else "middle"]+=1
            assert before[-1]==after[at]==step and before[:-1]==after[:at]+after[at+1:]==original
            assert step[0]not in blocked
            assert 0<len(base.pattern.findall(step[0]))<=52
            assert step[2]in (c.CANCEL,c.DIALOGUE,WORD)
            if lex:
                x,y=lex.package(before),lex.package(after)
                assert len(x[0])==len(y[0])<=288
                max_length=max(max_length,len(x[0]))
                full_count+=len(x[0])
                for idx,visual in enumerate((x,y)):
                    coded[idx].update(pin(visual).encode())
                assert all(Counter(x[j])==Counter(y[j])for j in (0,1,2))
    assert set(counts.values())=={1024}and position==dict(first=2560,last=1280,middle=1280)
    for group in held.values():
        assert len(group)==120 and len(set(q[1]for q in group))==120
        for j in range(0,len(group),2):
            a,b=group[j:j+2]
            assert a[0]==b[0]and a[2]!=b[2]
    print(i,counts,position,pin(held),full_count,max_length,flush=True)
    for arm,x,y in zip(ARMS,bodies,coded,strict=True):
        print(arm,x.hexdigest(),y.hexdigest()if lex else "-",flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):course(i,Path(sys.argv[1])if len(sys.argv)>1 else None)
