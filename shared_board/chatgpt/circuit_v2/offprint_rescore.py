"""Regrade the published historical outputs. The raw responses and original grades stay fixed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import offprint_cases as c
from footlights_cases import deck as earliest
from loom_counts import rows,buckets
from report import output

def recover(study):
    source=buckets(rows("items",study),"seed","arm")
    crossed=study=="headline"
    origin="runs"if study in ("headline","footlights")else "fits"
    target=c.extended.deck()if crossed else earliest()if study=="footlights"else c.before.deck()
    swapped={c.pin(q):c.correct(q)for q in target if q["panel"]in c.PAIRED}
    for run in rows(origin,study):
        i,a=run["seed"],run["arm"]
        sample=source.pop((i,a))
        assert c.pin(sample)==run["items"]
        groups={}
        for z in sample:
            if not crossed and z["panel"]not in c.PAIRED:continue
            tag=swapped[z["case"]]
            assert tag["j"]==z["j"]and tag["part"]==z["part"]
            group=z["form"]if crossed else tag["panel"]
            for mode in c.extended.MODES if crossed else ("own",):
                prefix=mode+"_"if crossed else ""
                top=z[prefix+"top"]
                assert int(top in tag["rival"]and z[prefix+"majority"])==z[prefix+"hit"]
                # The old rival mass is the mass on the actually requested words.
                s=z[prefix+"wrong"]
                assert 0<=s<=100000050
                lower=int(top in tag["sites"]and s>50000000)
                upper=int(top in tag["sites"]and s>=50000000)
                assert not lower*z[prefix+"hit"]
                groups.setdefault((group,mode,z["j"]),[]).append((z[prefix+"hit"],lower,upper))
        for panel,mode in sorted(set(k[:2]for k in groups)):
            batch=[groups[panel,mode,j]for j in range(48)]
            assert all(len(q)==4 for q in batch)
            stats={}
            for k,label in enumerate(("historical","correct","upper")):
                stats[label]=sum(all(x[k]for x in q)for q in batch)
                stats[label+"_hits"]=sum(x[k]for q in batch for x in q)
            yield dict(source=study,seed=i,arm=a,panel=str(panel)if not crossed else "form"+str(panel),
                mode=mode,items=run["items"],**stats)
    assert not source


def complete():
    return [v for study in ("footlights","footlightsr","crossfade","headline")for v in recover(study)]


if __name__=="__main__":
    values=complete()
    if "--record"in sys.argv:
        for j in range(0,len(values),300):output(f"offprint_history_{j//300+1:03d}.csv",values[j:j+300])
    assert values==list(rows("history","offprint"))
    for study,y in buckets(values,"source").items():
        normal=[v for v in y if v["mode"]=="own"]
        print(study,len(normal),*(sum(v[k]for v in normal)for k in
             ("historical","correct","upper","historical_hits","correct_hits","upper_hits")))
    print("rounding differences",sum(r["upper_hits"]-r["correct_hits"]for r in values))
