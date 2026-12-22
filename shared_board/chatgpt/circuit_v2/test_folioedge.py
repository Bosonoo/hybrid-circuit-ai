"""FOLIOEDGE. Position controls and paired crops."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from folioedge_run import task,LOCK,changed,torch,body,examine,inspect


def fixture():
    assert task.lock()==LOCK
    a="Gora, my good friend."
    b="Fam was there."
    assert task.crop(a,1)=="Gora,"
    assert changed(a,b)=="Gora was there."
    assert changed(b,a)=="Fam, my good friend."
    assert changed("",a)==changed(a,"")==""
    torch.set_num_threads(1)
    torch.manual_seed(task.BASE)
    for kind in ("circuit","gru"):
        net=body.Cell(kind)
        x,w=inspect(net,[a,""])
        assert x[1]=="?" and not w[1].any()
        x=examine(net,(0,0,0,0,0))
        assert x[0]["correct"]==x[0]["fixed"]==2*task.N
        y=examine(net,(1,1,1,1,1))
        assert y[0]["correct"]==y[0]["fixed"]==0
    print("FOLIOEDGE",LOCK)


if __name__=="__main__":
    with torch.no_grad():
        fixture()
