"""Synthetic fixtures for MOTIF. Never load any case archive."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_cell as c


def test():
    rails=c.rc.alphabet()
    lead="Susan first found a key."
    rival="James first found a box."
    opening=c.history(rails,lead)
    other=c.history(rails,rival)
    context="she walked home by the sea. "*7
    raw=c.trial(rails,lead,context+"Susan came back.","Susan","James",other,c.NEW[0])
    assert raw["eligible"] and raw["point"]==0 and raw["positions"].tolist()==[43]
    assert raw["sites"][0,0]<.5 and raw["sites"][1,0]>.9 and raw["sites"][3,0]>.9
    assert c.analyze(raw,"fixed",np.empty(0),0.)["timed"]==1
    earlier=c.trial(rails,lead,"John followed. "+context+"Susan saw it.","Susan","James",other,c.NEW[0])
    x=c.analyze(earlier,"fixed",np.empty(0),0.)
    assert x["timed"]==0 and x["prior"]==x["noticed"]==1 and x["first"]==1
    short=c.trial(rails,"","Susan came.","Susan","James",other,c.NEW[0])
    assert not short["eligible"] and short["pulses"]==0
    # The forecast is determined before an arbitrary suffix or any assignment label.
    twin=c.trial(rails,lead,context+"Susan saw the bus and cried out.","","",opening,c.INSERT[1])
    assert np.array_equal(raw["normal"],twin["normal"])
    assert not twin["eligible"]
    p=[raw,short,earlier]
    for arm in c.ARMS:
        w,t=c.fit(p,arm)
        assert np.isfinite(t) and np.isfinite(w).all()
        q=c.analyze(short,arm,w,t)
        assert q["unscheduled"]==q["noticed"]==0
        if arm=="blind":
            assert c.analyze(raw,arm,w,t)["suppressed"]==0
        es,t0=c.fit([short],arm)
        assert c.analyze(short,arm,es,t0)["initiated"]==0
    assert np.array_equal(c.history(rails,lead).writer,opening.writer)
    # Tied negative and desired proposals should prefer silence.
    t=c.threshold([dict(clean=.2,early=-1000.,push=.2,bystander=.2)])
    assert t==.2


if __name__=="__main__":
    test()
    print("MOTIF history, word bounds, timing, sham, exchange, disappearance and ties OK")
