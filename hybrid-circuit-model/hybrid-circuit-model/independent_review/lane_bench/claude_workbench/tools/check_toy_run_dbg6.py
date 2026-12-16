import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, '.')
import torch
import circuit_lang as cl, circuit_lang3 as c3, circuit_v1 as v1, circuit_v1_long as vl
with tempfile.TemporaryDirectory() as tmp:
    v1.OUT, c3.NETS = Path(tmp) / "res", Path(tmp) / "nets"
    cl.TEST_B, cl.TEST_CHARS = 8, 3000
    plan = vl.parse_plan("100x8x64,100x2x256")
    vl.run("toyF", "CFH", 1, "cpu", 0.125, 120_000, plan, own=0.005)
    rf = json.loads((v1.OUT / "toyF" / "CFH_s1.json").read_text())
    print("wiped" , "fresh_wiped" in rf, "cut", "fresh_cut" in rf, "own", rf["own_lr"], "reopened", rf["reopened"]["same"], rf["reopened"]["lines"])
    vl.digest("toyF")
    armf = vl.load("toyF", "CFH", 1)
    saidf = cl.say(armf, v1.SAMPLE[:3]); v1.unpoint()
    print("said same", saidf == rf["sample"][:3], saidf, rf["sample"][:3])
    f1 = vl.practise("toyG", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]; v1.unpoint()
    vl.practise("toyH", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, stop=150, save_every=50, own=0.005); v1.unpoint()
    ckf = torch.load(vl.place_path("toyH", "CFH", 2), weights_only=False)
    f2 = vl.practise("toyH", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]; v1.unpoint()
    fa, fb = f1.net.state_dict(), f2.net.state_dict()
    bad = [(k, float((fa[k].double()-fb[k].double()).abs().max())) for k in fa if not torch.equal(fa[k], fb[k])]
    print("links in st", "links" in ckf["st"], "own", ckf["own"], "unequal tensors", len(bad), bad[:6])
    print("digest has links line", "the links:" in (v1.OUT / "toyF" / "digest.txt").read_text())
