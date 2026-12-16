"""The look script's run() end to end on a toy network of picture world 9, in a temporary folder (as the selftests do)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import torch  # noqa: E402

import circuit_v1_long as vl  # noqa: E402
import circuit_v1_real_look as look  # noqa: E402

v1, cl, c3 = vl.v1, vl.cl, vl.c3
keep = (v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS)
with tempfile.TemporaryDirectory() as tmp:
    v1.OUT, c3.NETS = Path(tmp) / "res", Path(tmp) / "nets"
    cl.TEST_B, cl.TEST_CHARS = 8, 3000
    try:
        plan = vl.parse_plan("100x8x64,100x2x256")
        torch.manual_seed(0)
        vl.set_world("toyL", 9)
        vl.use_world(vl.world_of("toyL"))
        vl.run("toyL", "CFB", 1, "cpu", 0.125, 120_000, plan, own=0.005, new=0.002)
        v1.unpoint()
        vl.use_world(1)
        look.run("toyL", "CFB", [1])
        j = json.loads((v1.OUT / "toyL" / "real_look.json").read_text())
        rows = j["rows"]["1"]
        assert len(rows) == 36 and j["world"] == 9 and j["seeds"] == [1]
        assert all(set(r["kind"]) == {"clean", "real", "own"} for r in rows)
        assert all(r["kind"]["clean"] in look.NAMED and r["kind"]["real"] in look.NAMED and r["kind"]["own"] in look.OWN for r in rows)
        print("rows", len(rows))
        print(json.dumps(rows[0])[:700])
        print("END TO END OK")
    finally:
        v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS = keep
        vl.use_world(1)
