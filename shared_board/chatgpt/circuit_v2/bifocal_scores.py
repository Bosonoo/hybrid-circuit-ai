"""Retention against BOTH parents. No aggregation across arms or new training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from beacon_scores import ARMS,score
import spectra_scores
import report


def optics(seed):
    path=Path(f"v2bifocallight{seed}")
    here=Path(f"v2beaconr{seed}")
    cfg=report.read(path/"settings.json")
    assert cfg["sha256"]==report.read(f"v2bifocal{seed}/bifocal.json")["sha256"]
    assert cfg["seed"]==seed and not cfg["os_input"] and not cfg["updates"] and cfg["ticks"]==160
    names=set()
    for panel in range(2):
        prior=report.read(here/f"panel_{panel}_1.json")
        expected={v["name"] for v in prior["questions"]}
        assert len(expected)==8 and not (names&expected)
        names|=expected
        for flag in (0,1):
            item=report.read(path/f"panel_{panel}_{flag}.json")
            assert item["steady"]==bool(flag)
            assert item["origin"]==prior["origin"]==24210037+5003*seed+panel*830003
            assert item["questions"]==prior["questions"]
            for arm,base,trial in zip(ARMS,prior["tests"],item["tests"],strict=True):
                assert base["arm"]==trial["arm"]==arm and base["layouts"]==trial["layouts"]
                row=score("bifocal",seed,trial)
                loss=gain=0
                for a,b in zip(base["rows"],trial["rows"],strict=True):
                    assert (a["target"],a["cursor"])==(b["target"],b["cursor"])
                    loss+=int(a["complete"] and not b["complete"])
                    gain+=int(b["complete"] and not a["complete"])
                yield dict(**row,panel=panel,connected=flag,loss=loss,gain=gain,sha256=cfg["sha256"])


def retention(seed,panel):
    prior=spectra_scores.dest("bifocal",seed,panel)
    if not (report.DATA/prior).exists():
        return []
    info=report.read(f"v2bifocal{seed}/bifocal.json")
    assert info["legacy"]==12 and info["lost"]==0 and info["weight_gap"]==0.
    assert info["source"]==report.read(f"v2spectra{seed}/spectra.json")["sha256"]
    out=[]
    for base in ("lens","spectra"):
        if not (report.DATA/spectra_scores.dest(base,seed,panel)).is_file():
            continue
        row,_=spectra_scores.compare("bifocal",base,seed,panel)
        s,items,_,_,_=spectra_scores.visit("bifocal",seed,panel)
        _,old,_,_,_=spectra_scores.visit(base,seed,panel)
        loss=sum(int(a["ink"] and not b["ink"]) for a,b in zip(old,items,strict=True))
        check=row["qualified"] and not loss
        out.append(dict(against=base,**row,primary=s.get("primary"),ink_loss=loss,ok=check))
    return out


def emit():
    light=[]
    outcomes=[]
    for seed in (1,2,3):
        if (report.DATA/f"v2bifocallight{seed}"/"done.json").is_file():
            light.extend(optics(seed))
        for p in range(-1,13):
            outcomes.extend(retention(seed,p))
    if light:
        report.output("bifocal_light.csv",light)
    if outcomes:
        report.output("bifocal_visits.csv",outcomes)
    print("checked",len(light),"light conditions",len(outcomes),"comparisons",
          sum(int(t["ok"]) for t in outcomes),"with full retention")


if __name__=="__main__":
    emit()
