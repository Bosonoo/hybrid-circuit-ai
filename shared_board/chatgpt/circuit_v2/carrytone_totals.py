"""Recount paired decisions and voltage checks from CARRYTONE."""
from statistics import median


def compute(t,i):
    vals=[r for r in t["votes"]if r["seed"]==i]
    signals=[r for r in t["signals"]if r["seed"]==i]
    assert len(vals)==9*304 and len(signals)==3*152
    for kind in ("rc","bag","gru"):
        for a in ("start","drill","notice"):
            key=dict(seed=i,kind=kind,arm=a)
            votes=[r for r in vals if r["kind"]==kind and r["arm"]==a]
            assert len(votes)==len(set(v["row"]for v in votes))==304
            sample={(r["style"],r["j"],r["n"],r["span"],r["y"]):r for r in votes}
            assert len(sample)==304
            def passed(r):return int(r["exact"]and (r["stop"]>.5)==(r["y"]==0))
            def correct(style,j,n=-1,span=-1):
                return int(all(passed(sample[style,j,n,span,y])for y in range(2)))
            totals={}
            for label in ("bare","early","late","change","observed","matched"):
                block=[z for z in votes if z["style"]==label]
                heads=[z for z in block if not z["y"]]
                stops=sum(passed(r)for r in heads)
                goes=sum(passed(r)for r in block if r["y"])
                both=sum(correct(label,z["j"],z["n"],z["span"])for z in heads)
                assert len(heads)*2==len(block)
                totals[label]=both
                t["panels"].append(dict(**key,style=label,pairs=len(heads),both=both,stop=stops,
                    missed=len(heads)-stops,go=goes,exact=sum(z["exact"]for z in block),
                    overlap=sum(z["overlap"]for z in block)))
            lost=restored=better=worse=0
            trace={r["first"]:r for r in signals if r["arm"]==a}
            for span in (0,1):
                sizes=[]
                balance=[]
                for j in range(8):
                    for n in range(4):
                        plain=correct("bare",j)
                        before=correct("early",j,n,span)
                        after=correct("late",j,n,span)
                        lost+=plain*(1-before)
                        restored+=before*(1-plain)
                        better+=after*(1-before)
                        worse+=before*(1-after)
                        if kind=="rc":
                            z=trace[sample["early",j,n,span,0]["row"]]
                            sizes.append(z["common"])
                            balance.append(z["remaining"])
                if kind=="rc":
                    assert len(sizes)==len(balance)==32
                    use=[value for value in balance if value>=0]
                    surviving=median(use)if use else -1.
                    t["attenuation"].append(dict(**key,span=span,n=len(balance),
                        valid=len(use),median_tail=median(sizes),retained=surviving))
            gain=totals["late"]-totals["early"]
            assert better-worse==gain and totals["early"]==totals["bare"]*8-lost+restored
            eligible=int(kind=="rc"and gain>=8 and lost>=8 and len(use)==32 and 0<=surviving<.5)
            passed_all=int(totals["early"]==totals["late"]==64 and totals["change"]==8
                       and all(passed(z)for z in votes if not z["y"])
                       and sum(passed(z)for z in votes if z["y"])>=.95*152)
            t["decisions"].append(dict(**key,**totals,lost=lost,restored=restored,
                 better=better,worse=worse,gain=gain,delay=eligible,meets=passed_all))
