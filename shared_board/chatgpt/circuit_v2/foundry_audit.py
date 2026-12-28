"""FOUNDRY. Compare token counts, role targets, shuffled examples and unseen pairs before learning."""
from pathlib import Path
import sys,hashlib
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import (ARMS,N,STEPS,SLOTS,pin,deck,validate,old,FRESH,SEEN,EVENTS,OBJECTS,
                            TRIALS,LESSONS,batch,pattern,Lexicon,c)

DECK="0813939ece5ca597cf9cf059736cd1faa3d68cc06da12f489b2ada7365fba3a6"


def audit(h,i):
    assert validate()==DECK
    lex=Lexicon(h,i)
    held={v[5]for v in deck()}
    ids={s for v in deck()for p in v[8].values()for s in p}
    lesson_counts={a:Counter()for a in ARMS}
    links={a:Counter()for a in ARMS}
    curves={a:hashlib.sha256()for a in ARMS}
    opportunity=Counter()
    longest=maximum=0
    total=Counter()
    exposures=Counter()
    for j in range(1,STEPS+1):
        batches=[batch(i,j,arm)for arm in ARMS]
        assert batches[0][4:]==batches[1][4:]==old.batch(i,j)[4:]
        assert sum(t!=s for t,s in zip(*batches,strict=True))==2
        rows=[]
        for arm,r in zip(ARMS,batches,strict=True):
            assert len(r)==N and all(1<=len(t)<=SLOTS for t in r)
            steps=[]
            for v in r:
                steps.append(lex.package(v))
                for line in v:
                    assert 1<=len(pattern.findall(line[0]))<=52,line[0]
                    maximum=max(maximum,len(pattern.findall(line[0])))
                    longest=max(longest,len(lex.pieces(line)[0]))
            rows.append(steps)
            tag=[pin(r)]+[pin(w)for w in steps]
            curves[arm].update(pin(tag).encode("ascii"))
            for k in range(0,4,2):
                a,b=r[k:k+2]
                assert len(a)==len(b)==3 and a[0]==b[0] and a[0][0]not in held
                head,roles=a[0],tuple(w[0]for w in a[0][-1][:2])
                pair=tuple(OBJECTS.index(v)for v in roles)
                assert pair in SEEN and pair not in FRESH
                for u in (a,b):
                    q,reply,kind,who,_=u[1]
                    lesson_counts[arm][kind]+=1
                    assert q not in ids and u[-1][2]=="place"
                    source=1-roles.index(u[-1][3][0])
                    if who:assert who[0]==roles[source]
                    if kind==c.TALE:
                        goal,=[n for n,v in enumerate(EVENTS)if v.result.capitalize()+"."in reply]
                        pos=pair.index(goal)
                        links[arm][pair[source],goal]+=1
                        assert arm=="vary"or source==pos
                        for z,word in enumerate(roles):
                            claim=EVENTS[pair[source^pos^z]].result
                            left=q.index("the "+word)
                            assert 0<q.index(claim)-left<34
            if arm==ARMS[0]:exposures[pair]+=1
        for m in range(4):
            x,y=(Counter(v for e in part for v in e[m])for part in rows)
            assert x==y,(i,j,m,x-y,y-x)
        n=max(len(v[0])for part in rows for v in part)
        tick=(n+31)//32*32
        assert tick<=384
        selected=rows[0]
        total.update(ticks=N*tick,live=sum(len(v[0])for v in selected),
            pieces=sum(u>=0 for v in selected for u in v[1]),marked=sum(u>=2 for v in selected for u in v[2]))
        opportunity[LESSONS[(j-1)%8]]+=4
    assert len(exposures)==24 and min(exposures.values())>0
    assert list(map(len,links.values()))==[8,56]
    assert lesson_counts["steady"]==lesson_counts["vary"]==dict(story=1280,tool=960,stop=320)
    assert longest<=128
    print("FOUNDRY",i,"lessons",dict(opportunity),"max words/reply pieces",maximum,longest,
          "min pair",min(exposures.values()),"matched tokens",dict(total),flush=True)
    print(i,tuple(t.hexdigest()for t in curves.values()),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):audit(Path(sys.argv[1]),i)
