"""Optical persistence, expiry, release and visible label checks."""
from pathlib import Path
import sys
import os
import unittest
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from afterimage_cell import unlit,advance,covered,Retina,State,aim,MAXAGE,CURRENTS
from afterimage_run import (paired,config,assemble_model,Reading,layout,locate,visit,PARENTS,
                         parity,replay,plain_equal,start,QUIET)
from notepad_desk import perform
from notepad_cases import panel
from test_notepad_run import current

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


class Checks(unittest.TestCase):
    def test_edge(self):
        assert sum(x.size for x in unlit())==CURRENTS
        assert config(PARENTS[0],1)["age"]==12
        g=np.random.default_rng(91)
        light=g.integers(0,222,(89,90,3),dtype=np.uint8)
        def frame(x,y):
            rgb=light.copy()
            rgb[y-4:y+5,x-4:x+5]=[24,80,160]
            return rgb
        def update(x,y,state):
            view=frame(x,y)
            return advance(view,(np.array([x,y]),0),state)
        for x,y in ((6,12),(83,82),(29,28)):
            u=update(x,y,unlit())
            assert np.array_equal(covered(frame(x,y),u),frame(x,y))
        u=update(20,37,unlit())
        u=update(26,37,u)
        rgb=frame(26,37)
        assert np.array_equal(covered(rgb,u)[33:42,25:31],light[33:42,25:31])
        assert not np.array_equal(covered(rgb,u)[33:42,22:25],light[33:42,22:25])
        for _ in range(MAXAGE):
            u=update(26,37,u)
        assert np.array_equal(covered(rgb,u),rgb)
        u=update(20,37,unlit())
        marked=rgb.copy()
        marked[8,8]=255
        expired=advance(marked,(np.array([26,37]),0),u)
        assert np.array_equal(covered(marked,expired),marked)
        assert np.array_equal(covered(rgb,unlit()),rgb)

    @torch.inference_mode()
    def test_occluded(self):
        actor,bank,_=assemble_model(ROOT,PARENTS[0],1)
        info=dict(layout=layout(10015,8,1),kind="natural",index=2,expected=0)
        screen=Reading(bank,info["layout"],"Choose.","")
        x0,y0=screen.tiles[screen.labels.index(0)]
        # Sweep across the corner of a visible button. The examiner
        # chooses the cursor's path here only to test the sensing code.
        x=x0-65
        y=y0-20
        screen.x=x-10
        screen.y=y
        screen.changed=True
        policy=Retina(actor,True)
        before=start(policy,info)
        initial=advance(screen.frame(),locate(screen.frame()),before.surface)
        # The old cursor also hid the leftmost column at x-6. Preserve
        # its earlier genuinely visible position, four pixels further back.
        screen.x=x-6
        initial=advance(screen.frame(),locate(screen.frame()),initial)
        before=before._replace(surface=initial)
        screen.x=x
        screen.changed=True
        a=screen.frame()
        assert aim(actor.w,a,0) is None
        raw=Retina(actor,False).move(a,before)
        plain_equal(policy,before,a,raw)
        assert raw[1].closed==4
        result=policy.move(a,before)
        assert result[1].closed==0 and result[0][2]<.65,(result[1].closed,result[0])
        parity(result,policy.move(a,replay(before)))
        # A button covered on the very first frame cannot be invented.
        assert policy.move(a,start(policy,info))[1].closed==4
        for style in ("quiet","double"):
            q=dict(info,kind=style,index=87,expected=2 if style=="quiet" else 0)
            a,b=paired(actor,bank,q)
            assert a["clean"]==b["clean"]==1 and not a["attempted"]
        current(actor,1,"small")
        r=panel("train")[0]
        end,_,message,_,receipt=perform(policy,bank,r,"check",None,"")
        assert end and message=="small" and receipt["buttons"]==[1]
        assert receipt["complete"] and not receipt["down"]


if __name__=="__main__":
    unittest.main()
