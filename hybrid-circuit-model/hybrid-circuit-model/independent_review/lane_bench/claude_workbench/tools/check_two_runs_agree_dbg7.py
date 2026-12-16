import sys, tempfile
from pathlib import Path
sys.path.insert(0, '.')
import torch
import circuit_lang as cl, circuit_lang3 as c3, circuit_v1 as v1, circuit_v1_long as vl
if len(sys.argv) > 1: torch.set_num_threads(int(sys.argv[1]))
with tempfile.TemporaryDirectory() as tmp:
    v1.OUT, c3.NETS = Path(tmp) / "res", Path(tmp) / "nets"
    cl.TEST_B, cl.TEST_CHARS = 8, 3000
    plan = vl.parse_plan("100x8x64")
    outs = []
    for tag in ("A", "B"):
        a = vl.practise("toy" + tag, "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, places=False, own=0.005)[0]; v1.unpoint()
        outs.append({k: v.clone() for k, v in a.net.state_dict().items()})
    bad = [(k, float((outs[0][k].double()-outs[1][k].double()).abs().max())) for k in outs[0] if not torch.equal(outs[0][k], outs[1][k])]
    print("threads", torch.get_num_threads(), "unequal tensors between two identical uninterrupted runs:", len(bad), bad[:4])
    outs = []
    for tag in ("C", "D"):
        a = vl.practise("toy" + tag, "CF", 2, "cpu", 0.125, 120_000, plan, quiet=True, places=False, own=0.005)[0]; v1.unpoint()
        outs.append({k: v.clone() for k, v in a.net.state_dict().items()})
    bad = [(k, float((outs[0][k].double()-outs[1][k].double()).abs().max())) for k in outs[0] if not torch.equal(outs[0][k], outs[1][k])]
    print("CF: unequal", len(bad), bad[:4])
