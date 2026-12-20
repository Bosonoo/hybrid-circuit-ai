"""Keep an interrupted worker attempt separate from its successful retries."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_train import signature


def training_only(event):
    return {k:v for k,v in event.items() if k not in ("seconds","since","rate")}


def emit():
    tag="plainonceballadlarge1"
    saved=Path("v2orchardhalt"+tag)
    if not (report.DATA/saved/"progress.json").is_file():
        return
    pre=Path("v2orchardpre"+tag)
    fit=Path("v2orchardfit"+tag)
    config=report.read(saved/"settings.json")
    proof=report.read(saved/"proof.json")
    data=report.read(saved/"progress.json")
    assert report.read(pre/"settings.json")==config and report.read(pre/"proof.json")==proof
    assert config["view"]=="plain" and config["mode"]=="once" and config["seed"]==1
    assert config["family"]=="balladlarge" and config["steps"]==10240
    assert data[0]["config"]==signature(config) and data[2]["signature"]==signature(proof) and data[2]["exact"]
    assert [r["step"] for r in data]==[100,110,110,128,192,256,320]
    assert [r["kind"] for r in data]==["start","train","restart"]+4*["train"]
    compare=None
    if (report.DATA/fit/"progress.jsonl").is_file():
        later=report.read(fit/"progress.jsonl",True)
        assert proof==report.read(fit/"proof.json") and config==report.read(fit/"settings.json")
        compare=[training_only(a)==training_only(b) for a,b in zip(data,later)]
        assert len(compare)==7
    ledger=[]
    for i,r in enumerate(data):
        extra={}
        for k,label in enumerate(("response","terms","short","end")):
            loss,n=(r["costs"][k] if r["kind"]=="train" else ("",""))
            extra[label+"_loss"]=loss
            extra[label+"_n"]=n
        ledger.append(dict(arm=tag,attempt=1,reason="interrupted_unknown",last_logged=320,
             configuration=signature(config),restart=signature(proof),timing_included=0,
             retry_same_nontiming="" if compare is None else int(compare[i]),
             step=r["step"],kind=r["kind"],elapsed=r["since"],loss=r.get("loss",""),
             grad=r.get("grad",""),peak_grad=r.get("max_grad",""),count=r.get("n",""),
             seconds=r.get("seconds",""),rate=r.get("rate",""),
             body=r.get("lr",[""])[0],links=r.get("lr",[""])[-1],**extra))
    assert sum(r["n"] for r in data if r["kind"]=="train")==220
    assert all(math.isfinite(r["loss"]) for r in data if r["kind"]=="train")
    report.output("orchard_interrupted.csv",ledger)
    print("ORCHARD interrupted",len(ledger),"events","pending" if compare is None else sum(compare))
