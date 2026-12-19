"""Unassisted same-machine CPU test of a deposited, verified language fit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import argparse
import json
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import release
import book_request
from book_stream import digest
from scope_scores import PACKET


def measure(folder,run,packet,expected=PACKET,panel="scope",count=384):
    assert (panel,count) in (("scope",384),("north",640))
    metadata=json.loads((folder/(run+".json")).read_bytes())
    src=folder/(run+".f32")
    assert digest(src)==metadata["progress"][-1]["sha256"] and digest(packet)==expected
    dest=folder/(panel+"_"+run+".json")
    if dest.exists():
        raise FileExistsError("completed measurement")
    # Keep the same Reader and numerical questions as the usual request test.
    with TemporaryDirectory(dir=folder) as here:
        p=Path(here)
        (p/"plan.json").write_text(json.dumps(metadata["plan"]),encoding="utf8")
        shutil.copyfile(src,p/"parameters.f32")
        raw=book_request.run(SimpleNamespace(run=p,cases=packet,device="cpu"))
        assert raw["weights"]==metadata["progress"][-1]["sha256"] and raw["packet"]==expected
        assert len(raw["rows"])==count
        tmp=p/"measured.json"
        tmp.write_text(json.dumps(raw,separators=(",",":"),allow_nan=False),encoding="ascii")
        if dest.exists():
            raise FileExistsError("concurrent measurement")
        tmp.rename(dest)
    print(run,len(raw["rows"]),round(raw["seconds"],3),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--width",choices=("base","wide","large"),required=True)
    cli.add_argument("--course",choices=("echocharge","chapter","anchor","rivet","drain","bind","pool","weave","weavebind","weaverivet","weavedrain","cast","castoff","ballad","stanza","cadenza","solo","duet","chorus","speech","marathon","consort","pagebase","scrapbook","mingle","stock","crossbar","parallel","cutline","cord","dispatch","dispatchlink","anvil","wick","rival","glow","haze","glint","skiff","hull","moor","silt","reed","slate","quartz","rebind","bindery","fleck","spine","bookmark","practise","pad"),required=True)
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    args=cli.parse_args()
    run=args.course+args.width+str(args.seed)
    torch.set_num_threads(1)
    candidates=list(release.HOME.glob("v2workspace*/"+run+".f32"))
    assert len(candidates)==1
    measure(candidates[0].parent,run,release.HOME/"v2books/scope.json")
