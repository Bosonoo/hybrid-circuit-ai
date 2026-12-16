"""R3O. Primitive checks on practice strokes without fitted weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ink_report import np,torch,STEPS,TOUCH,STOP,HORIZON,replay,geometry
from ink_fit import practice,Stylus
from ink_test import move as runfilm
torch.set_num_threads(1)
w=practice(2,64)
policy=Stylus("C")
for mode in ["slip","open","forget"]:
 a=runfilm(policy,w,mode,"cpu")
 hits,ink,path,ticks,d=replay(a,w,mode)
 print(mode,len(a),ink.shape)
def oracle(i):
 x=w.start[i].numpy().copy()
 path=w.paths[i,:w.lengths[i]].numpy()
 a=""
 while (x!=path[0]).any():
  delta=np.sign(path[0]-x)
  x+=delta
  a+=str(STEPS.index(tuple(delta)))
 a+=str(TOUCH)
 for dx in np.diff(path,axis=0):
  a+=str(STEPS.index(tuple(dx)))
 return a.ljust(HORIZON,str(STOP))
best=[oracle(i) for i in range(len(w.start))]
hits,ink,_,_,_=replay(best,w,'open')
metrics=geometry(hits,ink,w.truth)
assert metrics["exact"].all() and metrics["success1"].all() and metrics["success3"].all()
print("teacher replay verified")
