"""Local regression. Use the exact first retired lease's three independent receipts."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seafold_repeat import w,install


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    config=w.read(root/"manifest.json")
    for arm in ("frozen","aligned","shuffled"):
        folder=root/("course_"+arm)
        record=w.read(folder/"exam.json")["proof"]
        net=w.build(root,config,"cpu",False).requires_grad_(False)
        if arm!="frozen":
            try:
                w.load_flat(folder/"editable.f32",w.select(net),w.CHANGE,record["final"])
            except AssertionError:
                pass
            else:
                raise AssertionError("observer failed to reject different digest")
        install(net,folder,record,arm)
        assert w.flat(net)==record["final"]
        wrong=dict(record,final="0"*64)
        try:
            install(w.build(root,config,"cpu",False),folder,wrong,arm)
        except AssertionError:
            pass
        else:
            raise AssertionError("corrupt whole-model proof accepted")
        print(arm,"whole model verified, corrupt proof rejected")
    print(w.digest(Path(__file__).with_name("seafold_repeat.py")))


if __name__=="__main__":
    assert not sys.flags.optimize
    run(Path(sys.argv[1])/"v2seafoldcourse1")
