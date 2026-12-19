"""Isolating reply-written links from the dialogue practice that uses them."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import afterword_scores
from afterword_cases import stamp,cases,LIMITS
from book_stream import digest
from ballad_scores import initial
from bind_scores import row

STUDY={"solo":"rivet","duet":"duet","chorus":"chorus"}


def donor_effect(kind,experiment,control,codec):
    assert experiment["run"]==control["run"]
    assert control["packet"]==stamp() and experiment["weights"]==control["weights"]
    assert experiment["updates"]==0 and not experiment["device"]
    size=len(list(cases()))
    results=[]
    for mode in ("same","erase","even","donor"):
        a,b=(v[mode] for v in experiment["results"])
        for j,t in enumerate((a,b)):
            assert len(t["answers"])==len(t["hits"])==size
            assert all(type(c) is int and 0<=c<=3072 for c in t["hits"])
            if mode=="same" or mode=="even" and kind=="duet" or mode in ("donor","even") and kind=="solo":
                assert not any(t["hits"])
                assert t["answers"]==control["results"][j]["echo"]
        n=live=donor=switched=0
        for i,(options,_) in enumerate(cases()):
            def answer(item):
                text,end=afterword_scores.decode(item,LIMITS[0],codec)
                return afterword_scores.label(text) if end else ""
            chosen=[answer(st["choose"][i]) for st in control["results"]]
            if set(chosen)!=set(options):
                continue
            old=[answer(st["echo"][i]) for st in control["results"]]
            now=[answer(t["answers"][i]) for t in (a,b)]
            n+=1
            live+=now==chosen
            donor+=now==chosen[::-1]
            switched+=now==chosen[::-1] and old==chosen
        results.append(dict(run=experiment["run"],mode=mode,eligible=n,own=live,donor=donor,flipped=switched,
                            changed=sum(c>0 for v in (a,b) for c in v["hits"]),
                            effect=bool(mode=="donor" and kind=="duet" and n>=24 and donor>=.6*n)))
    return results


def read(run,stem,width,seed,codec):
    paths=list(report.DATA.glob("v2workspace*/exchanged_"+run+".json"))
    if not paths:
        return
    f,=paths
    folder=f.parent.relative_to(report.DATA)
    x=row(run,codec)
    if x is None or x["scope"] is None or x["north"] is None or not x["spelling"]:
        return
    m=report.read(folder/(run+".json"))
    cfg=x["config"]
    assert cfg["kind"]==STUDY[stem] and cfg["shares"]==[5,3,8] and cfg["parts"]=="3,2,3" and cfg["duet"]
    assert cfg["size"]=={"wide":"medium","large":"large"}[width] and cfg["seed"]==seed
    assert cfg["target"]==12000 and cfg["length"]==256 and cfg["batch"]==16
    assert cfg["peak"]==.00036 and cfg["warm"]==250 and cfg["stop"]==3 and cfg["interval"]==1000
    assert cfg["answers"] and cfg["brief"] and cfg["clip"]==1
    prior=report.read(folder/("prose"+width+str(seed)+".json"))
    assert cfg["origin"]==prior["progress"][-1]["sha256"] and prior["progress"][-1]["through"]==32000
    x["initial"]=initial(folder,stem,width,m)
    file=folder/("afterword_"+run+".json")
    d=report.read(file)
    assert d["weights"]==x["info"]["weights"] and d["run"]==run
    assert not d["updates"] and not d["device"] and not d["stories"]
    x["responses"]=afterword_scores.choices(run,d,codec)
    control=report.read(folder/f.name)
    assert digest(report.DATA/file)==control["source"]
    x["causal"]=donor_effect(stem,control,d,codec)
    assert all(r["eligible"]==x["responses"]["divergent"] for r in x["causal"])
    return x


def effect(x,y):
    a,b=x["config"],y["config"]
    assert a["kind"]=="duet" and b["kind"] in ("chorus","rivet")
    for k in ("seed","size","count","data","origin","parts","shares","alphabet","optimizer","precision",
              "warm","target","peak","interval","batch","length","stop","clip","brief","answers"):
        assert a[k]==b[k],k
    assert x["initial"]==y["initial"]
    i=a["seed"]
    exposure=all(r["info"]["last"]==12000 and (r["info"]["replay"]==40960
                 if i==1 else r["info"]["first"]==0) and r["responses"]["replay"] for r in (x,y))
    diff=dict(run=x["info"]["run"],control=y["info"]["run"],seed=i,equal_and_replayed=exposure,
              additional_literals=len(x["old"]-y["old"])+len(x["extra"]-y["extra"]),
              additional_unsafe_scope=len(x["scope_risks"]-y["scope_risks"]))
    for key in ("mixed","fresh","scope","north","witness","quartets"):
        diff[key]=x[key]-y[key]
    for key in ("chose","immediate","recalled","complete","divergent","both_complete"):
        diff[key]=x["responses"][key]-y["responses"][key]
    diff["mechanism"]=any(r["effect"] for r in x["causal"])
    diff["memory"]=(exposure and diff["recalled"]>=12 and diff["complete"]>=8 and
                    diff["mixed"]>=-.02*640 and diff["fresh"]>=-.02*320 and not diff["additional_literals"])
    diff["behaviour"]=x["responses"]["development"]
    return diff


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    pairs=[]
    bank=[]
    for width in ("wide","large"):
        for seed in (1,2,3):
            group={stem:read(stem+width+str(seed),stem,width,seed,codec) for stem in STUDY}
            for r in group.values():
                if r:
                    bank.extend(r["causal"])
            for method in ("solo","chorus"):
                x,y=group["duet"],group[method]
                if x and y:
                    pairs.append(effect(x,y))
    if pairs:
        report.output("books_voicework.csv",pairs)
    if bank:
        report.output("books_voice_interventions.csv",bank)
    print(len(bank)//4,"speaker exams",len(pairs),"comparisons")


if __name__=="__main__":
    emit()
