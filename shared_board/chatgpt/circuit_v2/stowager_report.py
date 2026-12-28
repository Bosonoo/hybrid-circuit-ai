"""STOWAGER. Match private receipts. No text, states or logits in the public tables."""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from roundabout_counts import c,pack,pin,answers,STEPS,ARMS,N
from stowager_counts import total,verify,FIELDS,WRITES
from stowager_run import place,sha,read,code,DECK
from report import output


def report(home):
    tab={k:[]for k in FIELDS}
    assert DECK==c.seal()
    for i in (1,2,3):
        d=place(home,i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        proof=x["proof"]
        assert pin(proof)==x["stamp"]==y["stamp"]and proof==y["proof"]
        cfg=proof["cfg"]
        assert cfg["seed"]==i and cfg["deck"]==DECK and cfg["code"]==code()
        for b in WRITES:
            active=dict(seed=i,layer="keep")
            time=[];items=[]
            for a in ARMS:
                values=[int(v)for log in (x,y)for v in log["timing"][b+"_"+a]]
                assert len(values)==4*len(c.tests())and min(values)>0
                time.append(dict(**active,arm=a,batches=len(values),num=2*N,median_us=round(median(values)),
                              us=sum(values),pulse=6))
            for s,dep in c.tests():
                rec=proof["data"][f"{b}_{s}_{dep}"]
                for a in ARMS:
                    tape=rec["trial"][a]
                    stamp=pin(tape)
                    for j in range(N):
                        gold,hops=answers(s,dep,j)
                        row=dict(**active,style=s,depth=dep,arm=a,j=j,bank=rec["bank"],
                                 menu=rec["proposals"],signal=stamp,gold=pack(gold),need=pack(hops,7))
                        for name,k,radix in (("pick","decision",3),("at","turn",7)):
                            for n in STEPS:
                                v=[tape[str(r)][k][m][u][n-1]for m in (2*j,2*j+1)for r in (0,1)for u in (0,1,2)]
                                row[name+str(n)]=pack(v,radix)
                        items.append(row)
            write=[t for source in (x,y)for t in source["timing"][b+"_deposit"]]
            tab["runs"].append(dict(direction=b,deposit_us=sum(write),**active,**proof["base"][b],deck=DECK,writer=cfg["writer"],source=pin(cfg["code"]),
                 exam=pin(proof),repeat=sha(d/"repeat.json"),exam_ms=round(x["seconds"]*1000),
                 repeat_ms=round(y["seconds"]*1000),items=pin(items),time=pin(time)))
            tab["timings"].extend(dict(direction=b,**v)for v in time)
            tab["items"].extend(dict(direction=b,**v)for v in items)
    tab.update(total(**tab))
    for k,seq in tab.items():
        for j in range(0,len(seq),512):output(f"stowager_{k}_{j//512+1:03d}.csv",seq[j:j+512])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
