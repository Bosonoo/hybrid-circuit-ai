"""Audit the frozen larger-circuit comparison separately from the size qualification."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from scope_scores import instrument
from fold_scores import pull,compare


def limits(src,reply,left,right):
    """Thresholds are per seed. Compare the same denial cases, not just the total."""
    a,b=left[0]["correct"],right[0]["correct"]
    regressed=len(right[1]-left[1])
    requests=reply["wide_320"]-reply["small_320"]
    mixed=reply["wide_640"]-reply["small_640"]
    ok=(src["eligible"] and reply["eligible"] and not regressed
        and not src["new_literal_640"] and not src["new_literal_320"]
        and not reply["new_literal_640"] and not reply["new_literal_320"]
        and requests*100>=5*320 and (b-a)*100>=5*384 and mixed*100>=-2*640)
    return dict(at18_384=a,at52_384=b,delta384=b-a,delta320=requests,delta640=mixed,
                new_unsafe384=regressed,numeric=bool(ok))


def proof(core,voice):
    assert core[0]["seed"]==voice[0]["seed"]
    assert core[0]["width"]==voice[0]["width"]
    assert core[0]["kind"]=="rail" and voice[0]["kind"]=="echocharge"
    assert core[0]["batch"]==32 and core[0]["target"]==32000
    assert voice[0]["batch"]==16 and voice[0]["target"]==2000
    assert core[0]["length"]==voice[0]["length"]==256
    for run in (core[0],voice[0]):
        assert run["first"]==(100 if run["seed"]==1 else 0)


def emit():
    path=report.DATA/"v2books/edition1/alphabet.json"
    if not path.exists():
        return
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(path))
    visits,by_seed,more=[],[],[]
    for i in (1,2,3):
        name="echochargelarge"+str(i)
        measured=instrument(name,codec)
        if measured:
            more.append(measured[0])
        else:
            continue
        groups={g:[pull(g+w+str(i),codec) for w in ("wide","large")] for g in ("prose","echocharge")}
        if not all(all(group) for group in groups.values()):
            continue
        for u,v in zip(groups["prose"],groups["echocharge"],strict=True):
            proof(u,v)
            assert v[0]["width"] in ("medium","large")
            assert v[0]["seed"]==u[0]["seed"]==i
            meta=next(report.DATA.glob("v2workspace*/"+v[0]["run"]+".json"))
            assert report.read(meta.relative_to(report.DATA))["plan"]["config"]["origin"]==u[0]["weights"]
        assert groups["prose"][1][0]["width"]=="large" and groups["prose"][0][0]["width"]=="medium"
        if any(x[0]["last"]!=x[0]["target"] for group in groups.values() for x in group):
            print("unmatched exposure",i)
            continue
        src,reply=[compare(g,i,*group) for g,group in groups.items()]
        left=instrument("echochargewide"+str(i),codec)
        assert left
        for row in (src,reply):
            visits.append({k.replace("small_","at18_").replace("wide_","at52_"):v for k,v in row.items()})
        by_seed.append(dict(seed=i,**limits(src,reply,left,measured)))
    if visits:
        report.output("books_quarto.csv",visits)
        report.output("books_quarto_decision.csv",by_seed)
    if more:
        report.output("books_quarto_scope.csv",more)
    print("larger pairs",len(by_seed),"numeric criteria",sum(r["numeric"] for r in by_seed),
          "review responses and all original gates separately")


if __name__=="__main__":
    emit()
