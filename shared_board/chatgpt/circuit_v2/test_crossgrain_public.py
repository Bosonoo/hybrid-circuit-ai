"""Recount held vs rotated behaviours and pairwise gains from public data."""
from pathlib import Path
import sys,csv,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossgrain_totals as q
import test_foreshadow_public as first

def load(name):
    rows=[]
    for k,p in enumerate(sorted(first.ROOT.glob("crossgrain_"+name+"_[0-9][0-9].csv")),1):
        assert p.name.endswith("_%02d.csv"%k)
        with p.open(encoding="utf8",newline="")as f:
            data=[{k:first.integer(v)for k,v in z.items()}for z in csv.DictReader(f)]
            assert 0<len(data)<=900
            rows.extend(data)
    return rows


def main():
    trials=load("cases")
    fits=load("runs")
    authors={(z["seed"],z["arm"])for z in fits}
    assert len(authors)==len(fits)>0 and len(trials)==len(fits)*1152
    prior={(v["seed"],v["arm"],v["form"],v["j"],v["change"]):v for v in first.load("items")}
    for x in trials:
        assert (x["seed"],x["arm"]) in authors
        old=prior[x["seed"],x["arm"],x["form"],x["j"],x["d"]]
        assert old["occupation"]==x["who"]
        shift=dict(within=(0,0),east=(3,3),opposite=(6,6),west=(9,9),left=(3,0),right=(0,3))
        assert x["item"]==(old["instrument"]+shift[x["allocation"]][x["d"]%2])%12
        assert x["input_equal"]==(x["allocation"]=="within")
        assert x["text_equal"]==(x["digest"]==old["fingerprint"])
        for src,k in (("job_head","predict_job"),("tool_head","predict_item"),("effect_head","predict_effect"),
                      ("first_actor","first_job"),("first_tool","first_item"),("first_signal","first_effect")):
            assert x[k]==(x[src]==x["who" if k.endswith("job")else "item"])
        for p in ("batch","answers","digest"):assert re.fullmatch("[a-f0-9]{64}",x[p])
        assert x["direct"]==x["ask_job"]*x["ask_tool"]*x["ask_effect"]
        if x["input_equal"]and x["text_equal"]:
            assert all(x[a]==old[b]for a,b in (("facts","triple"),("event","event"),("strict","rigorous")))
        if x["input_equal"]and x["asks_equal"]:assert x["direct"]==old["short_all"]
    results=q.summarise(trials)
    for k,v in results.items():assert load(k)==v,k
    print("CROSSGRAIN",len(fits),"fits",len(trials),"stories",sum(z["lead"]for z in results["decision"]),"leads")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    main()
