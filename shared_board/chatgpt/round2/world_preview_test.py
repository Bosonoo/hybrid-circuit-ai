"""Check one live visit and a save/reopen in a disposable folder against the registered replies."""
from pathlib import Path
import argparse
import sys
import tempfile
import shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_desk import Session,points
from world_restart import archive,state_hash,WORK,setup,NAMES,make
from world_text import SAMPLE,restore
from lessons import load_json
from world_revision import make as turn


def verify(tag,n,make_model):
    record = load_json(WORK/f"{tag}_{n}_evening.json")
    expected = restore(record["first"])[:7]+restore(record["second"])[:6]
    assert len(expected)==len(SAMPLE)==13
    # Do not use any live visit as a starting point.
    through = Session(tag,n,enable=False,factory=make_model)
    got = [through.respond(q) for q in SAMPLE]
    assert not any(unknown for _,unknown in got)
    assert [line for line,_ in got]==expected
    for line in expected:
        if line.rstrip() and set(line.rstrip())<=set("6842"):
            assert len(points(line.rstrip()))==1+len(line.rstrip())
    with tempfile.TemporaryDirectory(dir=WORK) as fresh:
        file = archive(tag,n)
        shutil.copyfile(file,Path(fresh)/file.name)
        first = Session(tag,n,folder=fresh,factory=make_model)
        assert not first.loaded
        assert [first.respond(q) for q in SAMPLE[:7]]==got[:7]
        before = state_hash(first.state)
        del first
        second = Session(tag,n,folder=fresh,factory=make_model)
        assert second.loaded and state_hash(second.state)==before
        assert [second.respond(q) for q in SAMPLE[7:]]==got[7:]
        assert state_hash(through.state)==state_hash(second.state)
    print(tag,n,"13 recorded outputs reproduced singly and with a private restart",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag",default="DW1R",choices=("DW1","DW1R"))
    args = parser.parse_args()
    setup()
    for name in NAMES:
        verify(args.tag,name,turn if args.tag=="DW1R" else make)
