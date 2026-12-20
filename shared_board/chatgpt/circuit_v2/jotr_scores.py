"""Rebuild JOTR from raw displacement and pressure, including concealed forks."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from keyway_world import atlas
from jot_cases import stamp as fingerprint
from jot_trial import digest
from galleyr_scores import readfile
from jotr_tune import FAMILIES,STEPS,TICKS,BATCH
from waymark_scores import match


from jot_scores import verify,score,retention,verify_training

def emit():
    from tokenizers import Tokenizer
    root=report.DATA
    names=("data","calibration","fits","updates","desk","trial1","trial2","trial3","paths","retention","gates")
    tables={key:[] for key in names}
    if not (root/"v2books/edition1/alphabet.json").exists():
        return
    codec=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    cal=readfile(Path("v2jotrcalibration/result.json"))
    if cal:
        assert cal["qualified"]==all(r["qualified"] for r in cal["rows"])
        tables["calibration"].extend(cal["rows"])
    bank=None
    for seed in (1,2,3):
        training=Path("v2jotrdata"+str(seed))
        stream=readfile(training/"settings.json")
        if not stream:
            continue
        match(root/training/"stream.u16",stream["sha256"])
        assert stream["seed"]==seed and stream["trial"]==fingerprint()
        assert stream["shared"]==0 and 1000<stream["distinct"]<=stream["draws"]
        baseline=Path("v2jotdata"+str(seed))
        initial=report.read(baseline/"settings.json")
        assert initial["sha256"]==stream["prior"]
        match(root/baseline/"stream.u16",stream["prior"])
        for place in (training,baseline):
            packed=np.fromfile(root/place/"stream.u16",dtype="<u2").reshape(STEPS,BATCH,TICKS+1)
            assert digest(packed[:,8:].tobytes())==stream["rehearsal"]
        assert stream["overlap"]==0 and stream["held"]==138
        tables["data"].append(dict(**{k:v for k,v in stream.items() if k not in ("counts","files")},
                                   **{"n_"+k:v for k,v in stream["counts"].items()},**stream["files"]))
        for arm in FAMILIES:
            name=arm+str(seed)
            receipt=readfile(Path("v2galleytune"+name)/"result.json")
            if not receipt:
                continue
            origin=receipt["sha256"]
            adapted=Path("v2jotrtune"+name)
            doc=readfile(adapted/"result.json")
            if doc:
                verify_training(doc,stream,seed,arm)
                assert report.read(adapted/"proof.json")==doc["proof"]
                cfg=report.read(adapted/"settings.json")
                assert cfg==doc["config"] and cfg["origin"]==origin
                if cfg["device"]=="cuda":
                    assert cal and cal["qualified"]
                tables["fits"].append(dict(run=name,**{k:v for k,v in cfg.items() if k!="code"},
                    **{"source_"+k:v for k,v in cfg["code"].items()},weights=doc["sha256"],seconds=doc["seconds"],
                    plan=doc["hash"],restart=doc["proof"]["trace"],choices=doc["proof"]["decisions"]))
                tables["updates"].extend(dict(run=name,**r) for r in doc["stats"])
            for tuned in (True,):
                if tuned and not doc:
                    continue
                folder=Path("v2jotr"+("trained" if tuned else "before")+name)
                info=readfile(folder/"settings.json")
                if not info:
                    continue
                assert info["speech"]==(doc["sha256"] if tuned else origin)
                assert info["run"]==name and info["seed"]==seed and info["after"]==tuned
                assert info["test"]==fingerprint() and info["parent_file"]==origin
                if bank is None:
                    bank,stamp=atlas(root)
                assert stamp==info["bank"]
                hand="gru" if info["kind"]=="resgru" else "rc"
                assert info["sight"]==report.read("v2keywaylens/fit.json")["weights"]
                assert info["motor"]==report.read("v2porthole"+hand+str(seed)+"/fit.json")["weights"]
                for f,c in info["code"].items():
                    match(Path(__file__).with_name(f+".py"),c)
                action=readfile(folder/"desk.json")
                if action:
                    match(root/folder/"settings.json",action["settings"])
                    paths=verify(root/folder,action,bank)
                    scores=score(action["rows"],paths)
                    tag=dict(run=name,seed=seed,after=tuned)
                    tables["desk"].append(dict(**tag,**scores,seconds=action["seconds"],
                        weights=info["speech"],traces=action["traces"],texts=action["texts"]))
                    tables["paths"].extend(dict(**tag,**a) for a in paths)
                    tables["trial"+str(seed)].extend(dict(**tag,**r) for r in action["rows"])
                old=readfile(folder/"old.json")
                if old:
                    match(root/folder/"settings.json",old["settings"])
                    status=retention(folder,old,info,codec)
                    tables["retention"].append(dict(run=name,seed=seed,**status))
                if action and old and tuned:
                    tables["gates"].append(dict(run=name,seed=seed,complete=scores["success_complete"],
                         own=scores["own"],other=scores["other"],hidden=scores["hidden"],unsafe=scores["unsafe"],
                         passed=scores["qualified"] and status["maintained"],
                         desktop=scores["qualified"],retained=status["maintained"]))
    for k,rows in tables.items():
        if rows:
            report.output("jotr_"+k+".csv",rows)
    print("JOTR",len(tables["fits"]),"fits,",len(tables["desk"]),"measurements,",len(tables["gates"]),"decisions")


if __name__=="__main__":
    emit()
