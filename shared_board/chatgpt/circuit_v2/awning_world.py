"""Examination controls. Neither the layout selector nor the intended response enter the policy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookplate_world import Reading
from stationery_cases import scene,cases,signature,lock as previous

CONDITIONS=("same","move")


class Rotate(Reading):
    def step(self,signal):
        opened=self.viewing
        super().step(signal)
        # Rotate only after recording the label that was actually pressed.
        if self.viewing and not opened:
            self.labels=self.labels[1:]+self.labels[:1]
            self.changed=True


def opening(d,k):
    assert k in CONDITIONS
    return d["opening"].copy() if k=="same" else scene(967153+d["index"],True)


def setup(bank,d,k):
    v=d["source"]
    return (Reading if k=="same" else Rotate)(bank,opening(d,k),v["prompt"],v["body"])


def lock():
    group=cases()
    assert len(group)==48
    a,b=[[opening(d,k) for d in group] for k in CONDITIONS]
    assert len({d["scene"] for d in b})==48
    assert not {d["scene"] for d in a}&{d["scene"] for d in b}
    return signature((previous(),a,b))


if __name__=="__main__":
    print(lock())
