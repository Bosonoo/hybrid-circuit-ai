"""FOURCORNERS. Use the two-pass examiner with the new frozen cohort and masks.

Call with WORK exam, reverse and export in that order in fresh processes.
The reverse pass also reverses donor order, jobs and mask order.
Only trusted private scratch under the registered parent may be opened.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fourcorners_cases as c
import fourcorners_train as training


def verify(tr, root):
    """Reconcile every save, script and initial condition before intervention."""
    import factortable_exam as ex
    spent = tr.cost(root)
    assert 0 < spent <= tr.MAX_SECONDS
    inits, inputs, labels, configs = {}, {}, {}, {}
    for job in c.order():
        table, seed, arm = job
        path = tr.access(root/c.name(*job))
        cfg = ex.read(path/"config.json")
        chain, _ = tr.chain(path)
        assert tuple(x["step"] for x in chain) == c.SAVES
        assert [x["step"] for x in chain if x["replay"]] == [2000]
        assert (cfg["table"], cfg["seed"], cfg["arm"]) == job
        assert cfg["study"] == "FOURCORNERS" and cfg["parameters"] == 22144
        assert cfg["steps"] == c.SAVES[-1] and cfg["lr"] == .003
        assert cfg["adamw_decay"] == (0 if arm.endswith("0") else .2)
        assert cfg["design"] == c.signature(c.assignment(table))
        assert cfg["all_designs"] == training.DESIGN and cfg["masks"] == training.MASKS
        assert cfg["init"] == chain[0]["model"] == inits.setdefault(seed, cfg["init"])
        assert cfg["inputs"] == inputs.setdefault(table, cfg["inputs"])
        assert cfg["labels"] == labels.setdefault((table, arm.rstrip("0")), cfg["labels"])
        assert cfg["scripts"] == configs.setdefault("scripts", cfg["scripts"])
        assert all(x["cfg"] == c.signature(cfg) for x in chain)
        for k, ref in cfg["scripts"].items():
            assert c.filehash(HERE/(k+".py")) == ref
        series = [r for x in chain for r in x["curve"]]
        assert [r["step"] for r in series] == list(range(0, 8001, 25))
        assert all(x["model"] == x["curve"][-1]["model"] for x in chain)
    assert len(set(inits.values())) == len(set(inputs.values())) == 3
    assert len(set(labels.values())) == 6
    return spent


def examiner():
    # The reverse orientation is measured explicitly as B,A in the original
    # query code. The two winners must form identical matrices after transpose.
    # Store one orientation only. A fresh namespace keeps earlier studies intact.
    module = c.private("rulepatch_exam")
    module.grid = c.private("factortable_layout")
    module.grid.fixed = c.principal_masks
    module.c = c
    module.training = training
    module.verify = verify
    module.PREFIX = "fourcorners_"
    return module


if __name__ == "__main__":
    examiner().main()
