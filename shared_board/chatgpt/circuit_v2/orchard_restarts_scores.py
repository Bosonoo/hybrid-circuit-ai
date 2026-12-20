"""Status-bearing stops after the first ORCHARD interruption. Read only the small receipts."""
import math
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature
from orchard_stop_scores import training_only
import report

def emit():
    table=[]
    for record in sorted(report.DATA.glob("v2orchardhalt*/status.json")):
        saved=record.parent.relative_to(report.DATA)
        com=report.read(saved/"status.json")
        m=re.fullmatch(r"v2orchardhalt((plain|rival)(once|bare)(balladlarge|briefbase|equalres)([123]))(repeat)?",saved.name)
        assert m and com["attempt"]==(2 if m[6] else 1)
        tag=m[1]
        pre=Path("v2orchardpre"+tag)
        fit=Path("v2orchardfit"+tag)
        config=report.read(saved/"settings.json")
        proof=report.read(saved/"proof.json")
        data=report.read(saved/"progress.json")
        assert report.read(pre/"settings.json")==config and report.read(pre/"proof.json")==proof
        assert config["view"]==m[2] and config["mode"]==m[3] and config["family"]==m[4] and config["seed"]==int(m[5])
        assert config["steps"]==10240 and data[0]["config"]==signature(config)
        assert data[2]["signature"]==signature(proof) and data[2]["exact"]
        assert data[-1]["step"]==com["step"] and com["exit"]>0 and len(bytes.fromhex(com["log"]))==32
        assert com["step"]-100==sum(r["n"] for r in data if r["kind"]=="train")
        if tag=="rivalonceballadlarge2" and com["attempt"]==1:
            assert com["step"]==768 and com["exit"]==139
            assert [r["step"] for r in data]==[100,110,110]+list(range(128,769,64))
        compare=None
        if (report.DATA/fit/"progress.jsonl").is_file():
            later=report.read(fit/"progress.jsonl",True)
            assert proof==report.read(fit/"proof.json") and config==report.read(fit/"settings.json")
            compare=[training_only(a)==training_only(b) for a,b in zip(data,later)]
            assert len(compare)==len(data)
        print("ORCHARD stop",tag,com["attempt"],len(data),"events","pending" if compare is None else sum(compare))
        for i,r in enumerate(data):
            assert r["kind"] in ("start","train","restart","checkpoint")
            if r["kind"]=="train":
                assert all(math.isfinite(r[k]) for k in ("loss","grad","max_grad"))
            extra={}
            for k,label in enumerate(("response","terms","short","end")):
                loss,n=r["costs"][k] if r["kind"]=="train" else ("","")
                extra[label+"_loss"]=loss
                extra[label+"_n"]=n
            table.append(dict(arm=tag,attempt=com["attempt"],exit=com["exit"],last_logged=com["step"],
                  log_bytes=com["bytes"],log_sha256=com["log"],configuration=signature(config),restart=signature(proof),
                  retry_same_nontiming="" if compare is None else int(compare[i]),
                  step=r["step"],kind=r["kind"],elapsed=r["since"],loss=r.get("loss",""),
                  grad=r.get("grad",""),peak_grad=r.get("max_grad",""),count=r.get("n",""),
                  seconds=r.get("seconds",""),rate=r.get("rate",""),event=signature(r),
                  body=r.get("lr",[""])[0],links=r.get("lr",[""])[-1],**extra))
    if table:
        report.output("orchard_stops.csv",table)


if __name__=="__main__":
    emit()
