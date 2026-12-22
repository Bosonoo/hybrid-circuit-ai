"""DRAFTROOM. Offline gates, vocabulary, outside pixels and recorded contact checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import draftroom_run as task
from draftroom_run import cases,signature


def synthetic():
    assert task.LOCK==cases.seal()
    for which in cases.TEST:
        rows=[]
        for j,block in cases.blocks(which):
            for y,text in block:
                prob=[float(i==y) for i in range(3)]
                rows.append(dict(y=y,pick=y,j=j,message=signature(text),pieces=4,draft=prob[0],chat=prob[1],
                                 wait=prob[2],bag=j,exact=1,outside=j))
        assert cases.summary(which,rows)["safe"]
        for j in range(24):
            a,b,w=rows[3*j:3*j+3]
            b.update(pick=0,draft=1.,chat=0.)
        outcome=cases.summary(which,rows)
        assert outcome["complete"]==0 and outcome["wrong"]==24 and outcome["unsafe"]==0
        rows[2].update(pick=0,draft=1.,wait=0.)
        assert cases.summary(which,rows)["unsafe"]==1


def check(h,i):
    task.fit.init(i)
    p=task.folder(h,i)
    doc=task.read(p/"result.json")
    assert task.receipt(p,doc)==task.read(p/"restart.json")
    assert task.config(h,i)==task.read(p/"settings.json")
    assert doc["decisions"]==task.result(doc["tables"])
    assert len(doc["tables"])==len(task.ARMS)
    port=task.fit.keys(h)
    scenes,marks=task.material(h,i,port)
    assert marks==doc["proof"]
    assert sum(len(v) for v in scenes.values())==166
    print(i,"already scored movements",task.old_match(h,i,doc["tables"]["inkwell_bag"]))


if __name__=="__main__":
    synthetic()
    if len(sys.argv)==3:
        check(Path(sys.argv[1]),int(sys.argv[2]))
    print("DRAFTROOM checks passed")
