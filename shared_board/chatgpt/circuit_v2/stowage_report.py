"""STOWAGE. Verify replay and extract safe counts and trace checksums."""
from pathlib import Path
import sys,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stowage_counts import ARMS,TESTS,PANELS,PAIRS,grade,mirror,pack,total,verify,FIELDS
from stowage_run import place,read,pin,code,sha,DECK


def report(h):
    table={k:[]for k in FIELDS}
    for i in (1,2,3):
        d=place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(k+".json"))for k in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        assert cfg["seed"]==i and cfg["deck"]==DECK and cfg["files"]==code()
        data=dict(items=[],steps=[],timings=[])
        for a in ARMS:
            times=x["timing"][a]+y["timing"][a]
            assert len(times)==2*len(TESTS)and min(times)>0
            more=4096*int(a in ("register","scramble"))
            data["timings"].append(dict(seed=i,arm=a,extra=more,old=z["old"][a]["total"],
                     reference=z["old"][a]["proof"],us=sum(times),median_us=round(statistics.median(times))))
            for s,n,k in TESTS:
                u=z["results"][f"{s}_{n}_{k}"]
                for name in ("initial",*(PANELS if (n,k)==(6,24)else())):
                    obs=u[a][name]
                    assert obs["extra"]==more
                    q=obs["read"];old=u["advance"][name]["read"]
                    tag=dict(seed=i,arm=a,style=s,depth=n,load=k,shift=name)
                    stamp=pin(q)
                    for j in range(PAIRS):
                        correct=grade(s,n,k,j)
                        if name=="opposite":correct=mirror(correct)
                        row=dict(**tag,j=j,bank=obs["bank"],state=obs["state"],proof=stamp,gold=pack(correct))
                        for t,current in (("h",q),("baseline",old)):
                            for b in range(1,7):
                                row[t+str(b)]=pack([current[str(r)]["choices"][m][g][b-1]
                                          for m in (2*j,2*j+1)for r in (0,1)for g in (0,1,2)])
                        data["items"].append(dict(**row,pick=row["h6"],four=row["h4"],control=row["baseline6"]))
                    check=q["audit"]
                    for t in range(n):
                        def pick(name):return [u0[t]for v in check[name]for u0 in v]
                        def flags(name):return [int((u0>>t)&1)for v in check[name]for u0 in v]
                        aligned=flags("fit")
                        live=[int((u0&((2<<t)-1))==((2<<t)-1))for v in check["power"]for u0 in v]
                        data["steps"].append(dict(**tag,pulse=t+1,count=len(live),alive=sum(live),aligned=sum(aligned),
                            arrived=sum(a0*b for a0,b in zip(live,aligned,strict=True)),
                            individual=sum((u0>>t)&1 for v in obs["individual"]for u0 in v),
                            strength=round(statistics.median(pick("strength"))),cosine=round(statistics.median(pick("cosine")))))
        table["runs"].append(dict(seed=i,deck=DECK,source=pin(cfg["files"]),writer=cfg["writer"],ref=cfg["ref"],
            model=z["source"]["model"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
            **{k:pin(v)for k,v in data.items()}))
        for key,v in data.items():table[key].extend(v)
    table.update(total(**table))
    from report import output
    for key,g in table.items():
        for j in range(0,len(g),512):output(f"stowage_{key}_{j//512+1:03d}.csv",g[j:j+512])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
