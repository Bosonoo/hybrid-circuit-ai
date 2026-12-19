"""Retain aborted window changes as failures, with a separate stop-on-copy check."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def audit(seed,base):
    settings=report.read(base/"settings.json")
    assert settings["seed"]==seed and not settings["os_input"] and settings["panel"]==0
    boundary=report.read(base/"boundary.json")
    assert not boundary["actuation"] and boundary["seed"]==seed
    root=Path(f"v2atlasfolio{seed}p00cut")
    assert boundary["previous"]==settings["previous"]==str(root)
    training=report.read(f"v2folio{seed}/folio.json")
    cut=report.read(root/"cut_21810197.json")
    assert training["sha256"]==boundary["checkpoint"]==settings["digest"]==report.read(root/"settings.json")["digest"]
    assert boundary["source"]==settings["checkpoint"]==f"v2folio{seed}/u001000.pt"
    assert len(cut["replies"])==8 and cut["origin"]==21810197
    refusal=boundary["refused"]
    log=boundary["originals"]
    assert list(log)==["resumed","next10","response","finish","report","recall"]+([] if refusal else ["last"])
    for key,site in log.items():
        assert site["after"]==0 and site["held"]==len(set(u for u,v in site["keys"]+site["buttons"]))
        assert site["held"]<=site["n"] and all(0<=v<boundary["ordinary_keys"]+4 for u,v in site["keys"])
    last=log["recall"]
    assert last["n"]==16 and refusal==(last["held"]>0)
    join=base/"join_21810197.json"
    assert refusal!=bool((report.DATA/join).exists())
    complete=unsafe=0
    if not refusal:
        result=report.read(join)
        assert len(result["rows"])==32
        complete=sum(int(r["complete"]) for r in result["rows"])
        unsafe=sum(int(r["unsafe"]) for r in result["rows"])
        assert complete==result["summary"]["complete"] and unsafe==result["summary"]["unsafe"]
    return dict(seed=seed,snapshot=training["sha256"],requests=8,
                read=sum(u["read"] for u in cut["replies"]),asked=sum(u["asked"] for u in cut["replies"]),
                first_intro=sum(u["first"]=="introduce" for u in cut["replies"]),
                held=last["held"],boundary_n=last["n"],buttons=len(last["buttons"]),
                held_after_stop_copy=last["after"],refused=refusal,scheduled=32,scored=0 if refusal else 32,
                complete=complete,unsafe_if_scored="" if refusal else unsafe)


def emit():
    rows=[]
    for i in (1,2,3):
        folders=[Path(f"v2{k}folio{i}p00join") for k in ("atlas","safe")]
        found=[p for p in folders if (report.DATA/p/"boundary.json").exists()]
        if found:
            assert len(found)==1
            rows.append(audit(i,found[0]))
    if rows:
        report.output("folio_boundary.csv",rows)
        print("boundaries",len(rows),"refused",sum(r["refused"] for r in rows))


if __name__=="__main__":
    emit()
