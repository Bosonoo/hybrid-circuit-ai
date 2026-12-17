"""R3OPTIC. Verify code lengths and reconstruct strokes without fitted weights."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sheet_exam import PANELS,OUT,make,TAGS,MODES,SALTS,CODE,encode,decode,unit
from field_report import csv_rows,replay,measure


def run():
    root=OUT/CODE
    decks={(s,k):make(s,k) for s,k in PANELS}
    lengths={}
    for key,d in decks.items():
        ms=[encode(a) for a in d.sensor.numpy()]
        assert np.array_equal(np.stack(list(map(decode,ms))),d.sensor.numpy())
        lengths[key]=list(map(len,ms))
    rows=[]
    dates=[]
    for tag in TAGS:
        def read(study,suffix):
            return json.loads((OUT/study/(tag+suffix+".json")).read_text())
        record=read(CODE,"_test")
        old=read("R3FIELDR","_test")
        assert record["tag"]==tag and record["model"]==old["checksum"]==read("R3FIELD","_fit")["model"]
        assert record["bytes"]==4096
        ordered={(q["salt"],q["style"]):q for q in record["panels"]}
        assert len(ordered)==len(record["panels"]) and set(ordered)==set(decks)
        base=dict(model=tag[0],seed=int(tag[-1]))
        for (s,k),case in ordered.items():
            d=decks[s,k]
            assert case["proof"]==d.evidence()
            assert case["lengths"]==lengths[s,k]
            l=case["lengths"]
            assert len(case["dense"])==len(case["tile"])==len(l)
            identical=sum(a==b for a,b in zip(case["dense"],case["tile"],strict=True))
            match=""
            if s in SALTS:
                ref=old["panels"][f"{s}_{k}"]
                assert case["proof"]==ref["proof"]
                match=sum(a==b for a,b in zip(case["dense"],ref["actions"],strict=True))
            stats={}
            for name in ("dense","tile"):
                score=measure(replay(case[name],d),d)
                for label in ("success","components","clean","exact","finished","untouched"):
                    stats[name+"_"+label]=float(100*score[label].double().mean())
            err=max(case["error"])
            rows.append(dict(**base,style=k,salt=s,n=len(l),same=identical,archive=match,error=err,
                           state=case["state"],mean_bytes=np.mean(l),max_bytes=max(l),
                           passed=int(identical==len(l) and err<=1e-5 and match in ("",len(l))),**stats))
        a=np.array(record["benchmark_ns"])
        assert record["order"]==list(MODES) and a.shape==(768,1+len(MODES))
        assert np.array_equal(np.sort(a[:,0]),np.arange(768)) and a[:,1:].min()>0
        mm=a[:,1:]*1.e-6
        for j,arm in enumerate(MODES):
            q=mm[:,j]
            faster=(np.median(mm[:,0])/np.median(q))
            dates.append(dict(**base,arm=arm,n=len(q),build_ms=record["build_ns"]*1.e-6,
                              p50_ms=np.median(q),p95_ms=np.percentile(q,95),within20=100*(q<=20).mean(),
                              wins=100*(q<mm[:,0]).mean(),factor=faster))
        print(tag,"reconstructed",flush=True)
    csv_rows(root/"per_panel.csv",rows)
    csv_rows(root/"latency.csv",dates)


if __name__=="__main__":
    torch.set_num_threads(1)
    unit()
    run()
