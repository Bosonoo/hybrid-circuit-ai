from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordwatch_cell as m


def main():
    v=m.Familiar()
    v.teach("there there, Name! One.")
    assert v.pulses==2 and v.table.shape==(5,4096)
    v.close()
    assert v.signal("There")[0]==.75 and v.signal("Name")[0]==0.
    assert v.signal("There")[1]==0. and not v.table.flags.writeable
    try:
        v.teach("there")
    except AssertionError:
        pass
    else:
        raise AssertionError("practice continued")
    r=m.rc.alphabet()
    intro="Tessa went."
    twin=m.prior.history(r,"Yarra came.")
    book="there "*39+"Tessa said hello. There he was. They came too."
    voc={"natural":set(),"positive":set()}
    table=v.table.copy()
    trials=[]
    for msg in (book,book+" This extra sentence comes later."):
        z=m.prior.trial(r,intro,msg,"Tessa","Yarra",twin,m.NEW[0])
        plan,extra=m.project(v,z,msg,True,"Yarra",m.NEW[0],voc,True)
        assert plan["eligible"] and not extra["was_seen"]
        assert plan["sites"].shape==(4,m.PAD+2)
        assert plan["normal"][1,m.PAD]==.75
        assert np.array_equal(plan["sites"][0,m.PAD:],plan["sites"][3,m.PAD:])
        assert np.array_equal(m.columns(plan["normal"],"plain"),m.prior.columns(z["normal"],"full"))
        trials.append(plan)
    assert np.array_equal(trials[0]["sites"],trials[1]["sites"])
    assert np.array_equal(trials[0]["normal"],trials[1]["normal"][:3])
    for mode in m.ARMS:
        w,t=m.fit(trials,mode)
        a=m.analyze(trials[0],mode,w,t)
        assert a["point"]==40 and a["timed"]+a["masked"]==a["noticed"]
        if mode=="blind":
            assert a["suppressed"]==0
    assert np.array_equal(table,v.table)
    print("WORDWATCH verified")


if __name__=="__main__":
    main()
