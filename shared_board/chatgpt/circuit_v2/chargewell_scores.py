"""CHARGEWELL. Verify the prior state, answer and new numeric receipts."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from secondpostr_scores import report,c,get,file,old,level
from chargewell_totals import ARMS,BANKS,KINDS,tabulate


def study(t,i):
    root=Path(f"v2chargewell{i}")
    if not (report.DATA/root).exists():return
    parent=Path(f"v2secondpostr{i}")
    cfg,seal=get(parent/"settings.json")
    held=c.deck()
    assert c.SIGN(held)==cfg["data"]
    _,lex,pieces=old.contacts(report.DATA.resolve(),i)
    assert c.SIGN(lex)==cfg["lex"]and sha256(pieces.tobytes()).hexdigest()==cfg["letters"]
    decode={tuple(seq):k for k,seq in enumerate(pieces)}
    info={}
    for j,z in enumerate(held):
        info[j]=dict(j=j,panel=z["panel"],group=z["group"],world=z["world"],role=z["role"],
            **{name+label:lex.index(x)for label,k in (("_old","initial"),("_new","revised"))
                                 for name,x in zip(KINDS,z[k],strict=True)})
    for bank in BANKS:
        replay=root/(bank+"_replay.json")
        if not (report.DATA/replay).is_file():continue
        a,exam=get(root/(bank+"_exam.json"))
        b,signature=get(replay)
        v=a["proof"]
        assert v["settings"]==seal and v["seed"]==i and v["condition"]==bank
        assert b["exam"]==exam and b["signature"]==c.SIGN(v)and v["deck"]==c.SIGN(held)
        assert all(file(Path(__file__).with_name(k+".py"))==s for k,s in v["files"].items())
        first,check=get(parent/(bank+"_exam.json"))
        second,proof=get(parent/(bank+"_replay.json"))
        earlier=first["proof"]
        assert v["prior"]==second["exam"]==check and v["check"]==proof and second["signature"]==c.SIGN(earlier)
        assert v["source"]==earlier["model"]and earlier["settings"]==seal
        path=Path(f"v2secondpost{i}")if bank=="delayed"else parent
        weights,receipt=get(path/(bank+".json"))
        assert v["source"]==receipt and v["bank"]==weights["final"]and v["reader"]==weights["bank"]
        assert file(report.DATA/path/(bank+".npz"))==weights["weights"]
        t["runs"].append(dict(seed=i,bank=bank,source=receipt,net=v["bank"],prior=check,earlier=proof,
                   exam=exam,replay=signature,settings=seal,result=b["signature"],seconds=a["seconds"],again=b["seconds"]))
        for j,(obs,last)in enumerate(zip(v["items"],earlier["outputs"],strict=True)):
            out=dict(seed=i,bank=bank,j=j,mass=level(obs["u"]),weak=int(obs["u"]<.25))
            for mode in ARMS:
                r=obs["reads"][mode]
                if mode=="native":assert all(r[n]==last[n]for n in ("words","ties"))
                for name,seq,ambiguous,peak in zip(KINDS,r["words"],r["ties"],r["peak"],strict=True):
                    out[mode+"_"+name]=-2 if ambiguous else decode.get(tuple(seq),-1)
                    out[mode+"_peak_"+name]=peak
            t["output"].append(out)
        tabulate(t,i,bank,info)


def results(seeds=(1,2,3)):
    t=defaultdict(list)
    for i in seeds:study(t,i)
    return t


def emit():
    for key,rows in results().items():
        for j in range(0,len(rows),1800):
            report.output(f"chargewell_{key}_{j//1800+1:02d}.csv",rows[j:j+1800])
        print("CHARGEWELL",key,len(rows))


if __name__=="__main__":emit()
