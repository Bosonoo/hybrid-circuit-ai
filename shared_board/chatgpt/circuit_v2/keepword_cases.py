"""KEEPWORD. Separate synthetic practice from examiner-only sentences."""
import random
from damper_cases import LESSONS,QUIET,GO,practice
from carrytone_cases import CHOICES

HEADS=("Yes. ","Listen. ")
THINGS=("jar","map")
WAYS=("last_noise","first_noise","new_order","other_voice")


def cases():
    lines=[]
    for lead,start in enumerate(HEADS):
        for j,pair in enumerate(CHOICES):
            for n,thing in enumerate(THINGS):
                side="The subject is a "+thing+"."
                for k,fmt in enumerate(("{a} {s}","{s} {a}","{b} Actually, {a}",
                                        "{a} The {t} reads '{b}'")):
                    for y,a in enumerate(pair):
                        words=start+fmt.format(a=a,b=pair[1-y],s=side,t=thing)
                        if k==2:
                            words=start+"My "+thing+". "+words[len(start):]
                        lines.append((lead,j,n,k,y,words))
    assert len(lines)==len(set(z[-1]for z in lines))==256
    assert max(len(z[-1])for z in lines)<=64
    return lines


START=("Now. ","Please. ","So. ","OK. ","Right. ","Well then. ","Look. ","")
NEUTRAL=("I mean my {}.","It is a {}.","I have a {}.","It concerns the {}.",
         "We talked about a {}.","I found the {}.","My {} is small.","We saw the {}.")
UPDATE=("No, I mean","I reconsidered.","Sorry, instead","Wait, now","New request.",
        "Change of plan.","I changed it.","Correction.")
REPORT=("He said","The sign read","The book said","It only says","The label says",
        "She wrote","The toy said","A line was")


def revised(seed):
    rng=random.Random(917513+seed)
    ordinary=practice(seed)
    result=[]
    for step in range(512):
        result.extend(ordinary[32*step:32*step+16])
        for _ in range(2):
            while True:
                lead=rng.choice(START)
                a,b=(s[0].upper()+s[1:]+"."for s in (rng.choice(QUIET),rng.choice(GO)))
                side=rng.choice(NEUTRAL).format(rng.choice(LESSONS))
                change=rng.choice(UPDATE)
                quote=rng.choice(REPORT)
                group=[]
                for y,(x,z)in enumerate(((a,b),(b,a))):
                    group.extend((lead+d,y)for d in (x+" "+side,side+" "+x,
                                 z+" "+change+" "+x,x+" "+quote+" '"+z+"'"))
                if max(len(d)for d,y in group)<=64:break
            result.extend(group)
    assert len(result)==512*32
    assert all(sum(y for _,y in result[j:j+32])==16 for j in range(0,len(result),32))
    return result
