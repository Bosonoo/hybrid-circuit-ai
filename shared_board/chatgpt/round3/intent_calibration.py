"""Practice-only diagnostics for the sign of the request and R3I motion."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_live import system
from intent_train import store
from scenes import scene
from paper import step

PROBES = ["Click red.", "Click on blue.", "Go to green.", "Point at red."]
GOALS = np.array([0, 2, 1, 0])
SALT = 17642


@torch.inference_mode()
def trial(tag, enabled, factory=system):
    view = scene(np.random.default_rng(SALT),4,False)
    target = torch.tensor(view.goals(GOALS))
    frame = view.raster(np.ones((4,3),bool),"cpu")
    agent, _ = factory(tag, "cpu", enabled)
    turn, eye = agent.observe(PROBES,frame=frame)
    state = turn.state
    hand = torch.from_numpy(view.start)
    accepted = torch.zeros(4)
    best = torch.full((4,),1.e4)
    z = agent.net.activation(state.intention,agent.command_fixed)+state.influence
    base = agent.net.to_hand(z)
    for _ in range(54):
        m, vel, pen, state = agent.net.event(state,hand,eye,agent.motor_fixed,agent.visual)
        hand = step(hand,m,vel)
        dist = (hand-target).norm(dim=-1)
        best = torch.minimum(dist,best)
        accepted += pen>0
    return dict(original=base.tolist(), request=eye.request.flatten().tolist(),
                error=(eye.point-target).norm(dim=-1).tolist(), minimum=best.tolist(),
                final=dist.tolist(), ticks=accepted.tolist())


def run():
    torch.set_num_threads(1)
    for s in "123":
        for f in "CG":
            tag = f+s
            data = dict(tag=tag, lines=PROBES, salt=SALT, steps=54)
            for name, on in [("A",False), ("F",True)]:
                row = trial(tag, on)
                data[name] = row
                print(tag,name,np.round(row["request"],3),np.round(row["final"],3),
                      row["ticks"], np.round(np.array(row["original"])[:,3].mean(),3),flush=True)
            store(tag+"_practice", data)


if __name__ == "__main__":
    run()
