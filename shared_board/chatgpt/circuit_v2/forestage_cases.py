"""FORESTAGE. Expand just the physical episodes in the original Aligned schedule."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_cases as p
from playroom_cases import Lexicon,course,c,pin,STEPS,N,SLOTS,pattern,extra
from forestage_tales import MORE
from forestage_plan import free,schedule,serial

ARMS=("compact","broad")
assert list(MORE)==list(p.ITEMS)
assert len({q.goal for x in MORE.values()for q in x}|{v.goal for pair in p.SET.values()for v in pair})==192


SEALS=(
    "08a972afedd305611b9b87806b09437ff6a5776afd3d41e880da191297d2b9db",
    "cbf0e76e9b88ddd2df49ff1ddc61c4a00fb36b3ac92a572fb2e3960eecc5e522",
    "279a6ab8dbaba82918db438b10a2283d84cc9e9db2f1d526877184e154db8f46",
)
CYCLES=(
    ("lncjhmjdadiedcbfikhmmfangbmaencfjefmnbkgcnakdliabdeicefmeahjjllknekbhikgihhknggknabl"
     "agkffkniechcicjlekanjnefidfdbkmglcjdilafgagbbdcijdecalcnhbbjgihmfkcnjginahjnflkhjcdm"
     "jnamdehahefmdgldmhhlghgmblcakbmffgnkknfbifbebgcldjkabfcbihlchajbcglhfgmlfdeimbjniggf"
     "gmnhdkidedingclkiejlbjkinbfldciheljmdehdilehfjhmmncajakjfaackddjembleknegmbamgclemai"),
    ("lgjidehgfbhnbgnhcajdfieleancebknmdbmbjlifedlaifgafdcmfekhmjgeambhcjclgdkdbklnkblgjde"
     "njciliiflfchgmdfkjfjdabfcnajlbkljndfhkgdbecmdigbhembmkhgelijfnfnmkhdkmfdkbdgjeilhabi"
     "dmmhfmfhcmcgkaadckjfbnacimnjgkhijghcinenaheckebgajclaemhdnjimnjfklajjkkimfmbcbimjleh"
     "iklemibaglennalclncmglblfneadaicahlkagicdifmgchekhahnbhfeabifdgnakdngecbhggcjlniejkd"),
    ("hdhghlkmcdkgniglafbnfgejjldldbidghmbnjfcnfabeikjefikhbknjghaifghnikckhknnhhmckjahdgc"
     "dekjedmdjnmlcghmnjbcieleillnleemlaeafkaclalmcnhecadkekfbgldjeifjfjjdmjbafcaldbdjihag"
     "feilgmabjecgkhgcmidaadkmableacnibjklnigkfkmhgkajfigbjcchhiaibkijagmfhajcjblnimchkbne"
     "cnibebcneiilminelhnhbccgbghfdbadileffkdaanlmkgmddbgmdfkgmefeflnbfdmjnfnemhlcbmfdgjcm"),
)


@lru_cache(None)
def plan(i):
    """Decode the token-balanced study order, without inspecting any outcome."""
    assert i in (1,2,3)
    steps=free(i)
    keys=sorted(k for v in steps.values()for k in v)
    digits=[ord(c)-97 for c in CYCLES[i-1]]
    assigned=dict(zip(keys,zip(digits[::2],digits[1::2],strict=True),strict=True))
    assert pin(assigned)==SEALS[i-1]and all(0<=x<14 for x in digits)
    for task in steps.values():
        pairs=[assigned[u]for u in task]
        assert len(set(frozenset(z)for z in pairs))==14 and not any(a==b for a,b in pairs)
        assert Counter(z for v in pairs for z in v)=={x:2 for x in range(14)}
    return assigned


def transform(branch,old,left,right,b):
    intro,request,follow=branch
    cue,text,task,name,tags=request
    who=next(k for k in old if k.goal in cue and k.problem in text)
    assert text.count(who.problem)==text.count(who.acts[b])==text.count(who.end)==1
    assert cue.count(who.goal)==1 and task==c.TALE and not tags
    other=old[1-old.index(who)]
    cue=cue.replace(who.goal,"@").replace(other.goal,"%").replace("@",left.goal).replace("%",right.goal)
    text=text.replace(who.problem,"@").replace(who.acts[b],"%").replace(who.end,"#")
    text=text.replace("@",left.problem).replace("%",left.act).replace("#",left.effect)
    return intro,(cue,text,task,name,tags),follow


def batch(i,j,arm):
    assert arm in ARMS
    b=p.batch(i,j,"aligned")
    if arm=="compact"or j not in plan(i):return b
    obj,a,m,_,opp=p.order(i)[j]
    pair,b0=p.ITEMS[obj]
    left,right=[MORE[obj][n]for n in plan(i)[j]]
    old=[p.SET[pair][x]for x in (a,m)]
    for n,(u,v)in enumerate(((left,right),(right,left)),2):
        before=b[n]
        b[n]=transform(before,old,u,v,b0)
        assert b[n][0]==before[0]and b[n][2]==before[2]and b[n][1][2:]==before[1][2:]
        ask,answer=b[n][1][:2]
        assert u.goal in ask and (v.goal in ask)==bool(opp)
        assert u.problem in answer and u.act in answer and u.effect in answer
    if opp:assert Counter(pattern.findall(b[2][1][0]))==Counter(pattern.findall(b[3][1][0]))
    return b


def training(i,j,lex,arm):
    if arm=="compact"or j not in plan(i):return p.training(i,j,lex,"aligned")
    b=batch(i,j,arm)
    a=[lex.package(t)for t in b]
    w=max(len(z[0])for z in a)
    assert w<=384 and len(b)==N and all(1<=len(t)<=SLOTS for t in b)
    for n in (2,3):
        q=b[n][1]
        assert len(lex.pieces(q)[0])<=128 and len(pattern.findall(q[0]))<=52 and len(q[0])<=256
    _,_,size=p.training(i,j,lex,"aligned")
    assert w<=size,(i,j,w,size)
    return b,a,size


def audit(i,lex):
    assert serial(schedule(i,lex))==CYCLES[i-1]
    totals=[Counter(),Counter()]
    jobs=[[],[]];names=[set(),set()]
    diffs=Counter()
    for j in range(1,STEPS+1):
        data=[training(i,j,lex,a)for a in ARMS]
        (x,s,w),(y,t,z)=data
        assert x[:2]+x[4:]==y[:2]+y[4:]
        assert (x!=y)==(j in plan(i))
        if x==y:assert data[0]==data[1]
        diffs[z-w]+=1
        for k,(b,arr,size)in enumerate(data):
            n=totals[k]
            n["ticks"]+=len(b)*size
            jobs[k].append(dict(samples=[pin(b)]+[pin(z)for z in arr]))
            for r,(visit,(xx,yy,g,l))in enumerate(zip(b,arr,strict=True)):
                n["live"]+=len(xx)
                n["pieces"]+=sum(u>=0 for u in yy)
                if extra(j)and r in (2,3):
                    n["stories"]+=1
                    n["ordinary"]+=sum(v>=0 and u==1 for v,u in zip(yy,l,strict=True))
                    n["prompt"]+=len(lex.ids(visit[1][0]))
                    n["marked"]+=sum(v>1 and u==1 for v,u in zip(g,l,strict=True))
                    names[k].add(visit[1][1].split(". ")[1])
                else:n["game"]+=sum(q[2]==c.TALE for q in visit)
    assert [len(v)for v in names]==[24,192]and names[0]<names[1]
    for k,n in enumerate(totals):
        assert n["stories"]==480 and n["game"]==1280
        print(i,ARMS[k],course(jobs[k]),dict(n),flush=True)
    print("padded difference",dict(diffs),flush=True)
    assert totals[0]==totals[1] and diffs=={0:STEPS}
    return [(course(a),*[z[q]for q in ("ticks","live","pieces","ordinary")])for a,z in zip(jobs,totals,strict=True)]


if __name__=="__main__":
    for i in (1,2,3):audit(i,Lexicon(Path(sys.argv[1]),i))
