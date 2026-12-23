"""Independent WILLOW factorial statistics. Each bit represents one of four requests."""
from collections import defaultdict
PARTS=("opening","possession","working","request")
MODES=("live","key","bank")


def pair(before,after):
    assert before.keys()==after.keys()
    repairs=sum(after[k]>before[k]for k in after)
    spoiled=sum(after[k]<before[k]for k in after)
    return repairs,spoiled


def summarise(t,i,arm):
    keys=dict(seed=i,arm=arm)
    rows=[x for x in t["cases"]if x["seed"]==i and x["arm"]==arm]
    cells=defaultdict(dict)
    for row in rows:
        index=row["code"],row["mode"]
        key=row["j"],row["d"]
        assert key not in cells[index]
        cells[index][key]=row
    modes=MODES if arm!="gru"else MODES[:1]
    world={}
    pairs={}
    for n in range(16):
        for mode in modes:
            z=cells[n,mode]
            assert set(z)=={(j,d)for j in range(24)for d in range(4)}
            full={(j,d):int(r["jobs"]==r["tools"]==r["signals"]==15)for (j,d),r in z.items()}
            owners={(j,d):int(z[j,d]["jobs"]==z[j,d^2]["jobs"]==15)for j in range(24)for d in range(2)}
            world[n,mode]=full
            pairs[n,mode]=owners
            pos=sum(r["good"]for r in z.values())
            neg=sum(r["bad"]for r in z.values())
            flips=sum(r["favours"]for r in z.values())
            delta=pair(world[n,"live"],full)
            total=lambda k:sum(r[k]==15 for r in z.values())
            all4=sum(all(full[j,d]for d in range(4))for j in range(24))
            t["panels"].append(dict(**keys,code=n,mode=mode,n=len(z),jobs=total("jobs"),items=total("tools"),
                    signals=total("signals"),arrangements=sum(full.values()),groups=all4,owner_pairs=sum(owners.values()),
                    repairs=delta[0],spoils=delta[1],good=pos,bad=neg,favours=flips))
    loss=[]
    for col,name in enumerate(PARTS):
        repairs=spoils=won=lost=0
        for n in range(16):
            if n&(1<<col):continue
            other=n|(1<<col)
            a,b=pair(world[n,"live"],world[other,"live"])
            p,q=pair(pairs[n,"live"],pairs[other,"live"])
            repairs+=a
            spoils+=b
            won+=p
            lost+=q
            t["change"].append(dict(**keys,part=name,base=n,changed=other,n=96,gained=a,lost=b,
                       net_loss=b-a,owner_gain=p,owner_loss=q))
        loss.append(spoils-repairs)
        t["parts"].append(dict(**keys,part=name,n=768,gained=repairs,lost=spoils,net_loss=spoils-repairs,
                    pairs=384,pair_gain=won,pair_loss=lost))
    score=lambda w:sum(world[15,w].values())-sum(world[15,"live"].values())if w in modes else -1
    a,b=score("key"),score("bank")
    t["decision"].append(dict(**keys,working=loss[2],next_loss=max(loss[:2]+loss[3:]),
        loss20=int(100*loss[2]>=20*768),lead10=int((loss[2]-max(loss[:2]+loss[3:]))*100>=10*768),
        available=int(len(modes)>1),query=a,matrix=b,priority=int(a>=24 and a>=b+12)))
