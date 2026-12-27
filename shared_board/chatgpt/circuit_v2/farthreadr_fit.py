"""Isolated use of the frozen FARTHREAD trainer with variable practice wordings."""
from pathlib import Path
import sys
from unittest.mock import patch
from contextlib import contextmanager
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farthread_fit as fit
import farthreadr_cases as deck
from farthread_fit import (torch,pin,sha,ARMS,TRIAL,EXTRA,guard,fingerprint,
                           read,save,practice as previous,ref as parent)
from farthread_cases import parts

PINS=(
  ("b251e7e23e1f207a061e3e34d46bb89ee96b4a4725a40ea94da9e11d18c87246",
   "d46fc737214d2d218eb6d1d229940d0b966777e109bdfb7e94a43ef2d9088617"),
  ("2f17b985dcf52584121a8c665b9ef2acfcb1b05e09a60863a3665b3fa77ba0fc",
   "b0d33a12de8c7ccd63793a31820916ac37160a1a0085d077ef3a9f2a7bf4d0af"),
  ("10e1a22c6f5ae9a25cd66d1ef942bab5c475a19447726de63c383fd07e919522",
   "1ee434a1548a6c2230214e705404f3168dffaacfe9b1273389e243031c706e65"))
PROFILES=("parent","local","long","near","wide")


def path(home,i,arm):
    assert i in (1,2,3)and arm in PROFILES and home.is_dir()and home==home.resolve()
    folder=home/"v2farthreadr27"/(arm+str(i))
    assert folder.resolve()==folder and not any((d/".git").exists()for d in (folder,*folder.parents))
    return folder


def ref(i):
    base=parent(i)
    lesson,challenge=PINS[i-1]
    assert pin(deck.challenge(i))==challenge
    code=pin([sha(Path(__file__)),sha(Path(deck.__file__)),base["code"]])
    return dict(base,code=code,challenge=challenge,new=lesson)


def size(pool,order):
    lengths=[len(parts(t))for t,j in pool]
    return dict(words=sum(lengths[k]for batch in order for k in batch),
                padded=len(order)*len(order[0])*max(lengths))


def practice(i):
    pool,order,doc=previous(i)
    word=doc["word"]
    assert word==3584 and doc["anchor"]==8960 and len(order)==TRIAL
    new=deck.supply(i)
    assert len(new)==word and pin(new)==PINS[i-1][0]
    assert sum(a!=b for a,b in zip(new,pool[:word],strict=True))==1536
    assert all(parts(x)[a][0]==parts(y)[b][0]for (x,a),(y,b)in zip(new,pool[:word],strict=True))
    held=deck.blocked(i)
    assert held.isdisjoint(q for q,t in pool[:word]+new)
    challenge={q[5]for q in deck.challenge(i)}
    assert challenge.isdisjoint(t for t,k in pool)
    replacement=new+pool[word:]
    cfg=dict(doc,selection=pin(replacement),unique=len({q for q,t in new}),
             old_size=size(pool,order),new_size=size(replacement,order),targets=pin(
             [parts(t)[k][0]for t,k in new]))
    return replacement,order,cfg


@contextmanager
def revised():
    # These are the three immutable trainer arguments that were supplied
    # as module functions. This process owns a single training run at a time.
    assert fit.practice is previous and fit.ref is parent
    with patch.multiple(fit,path=path,ref=ref,practice=practice):
        yield
    assert fit.practice is previous and fit.ref is parent


def load(home,i,key,device="cpu"):
    assert key in PROFILES[1:]
    if key in ARMS:
        return fit.load(home,i,key,device)
    arm=ARMS[PROFILES.index(key)-3]
    with revised():
        extra,doc=fit.load(home,i,arm,device)
    # Confirm the two draws really are aligned, including the first state.
    prior=read(fit.path(home,i,arm)/"fit.json")
    assert prior["cfg"]["base"]==parent(i)
    for k in ("first","seed","engine","lr","token_budget","coefficients","arm"):
        assert doc["cfg"][k]==prior["cfg"][k]
    for k in ("batch","anchor","source","word"):
        assert doc["cfg"]["course"][k]==prior["cfg"]["course"][k]
    return extra,doc


def test(home,i):
    group,batch,details=practice(i)
    assert len(group)==12544 and len(batch)==1280 and len(batch[0])==32
    assert len({path(home,i,k)for k in PROFILES}|{fit.path(home,i,k)for k in ARMS})==7
    with revised():
        assert fit.ref(i)==ref(i)and fit.path(home,i,"long")==path(home,i,"long")
    print("FARTHREADR",i,details["targets"][:16],details["old_size"],details["new_size"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    phase=sys.argv[2]
    if phase=="test":
        for i in (1,2,3):test(home,i)
    else:
        assert phase in ("pre","fit")and sys.argv[3:]
        for tag in sys.argv[3:]:
            n,a=tag.split("/")
            assert a in ARMS
            with revised():fit.fit(home,int(n),a,phase)
            if phase=="fit":
                key=PROFILES[ARMS.index(a)+3]
                _,doc=load(home,int(n),key)
                print("FARTHREADR",n,key,doc["mark"]["hash"][:16])
