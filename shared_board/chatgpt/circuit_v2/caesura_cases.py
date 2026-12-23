"""CAESURA. Same words and labels, punctuation attached at the end of each pulse."""
from pathlib import Path
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wickerr_cases as old
from wickerr_cases import WIDTH,words,pulse,target,stamp,sha
COURSE="varied"
ARMS=("query","memory","both","late","pooled","gru")
BASE=("window","pooled","gru")
TESTS=(*old.TESTS,"front","flat","reader","second","quote")
MAIN=("common","novel","far","gaps","qualifier","front","reader","second")
NEW=(
    ("Please invent a name for the rescuer and use it to open your story.",
     "Which trade does the rescuer practise?",
     "Which object can still do the job?",
     "What sound or sight do people notice?"),
    ("Can you tell a tale about the warning? Start with a new name.",
     "Who has the one that will work? Give their occupation.",
     "Name what the rescuer should use.",
     "How will everyone know danger is coming? One word."))


def deck(i):
    yield from old.deck(i,COURSE)


def held(panel):
    assert panel in TESTS
    if panel in old.TESTS:
        yield from old.held(panel)
        return
    earlier=list(old.held("far"))if panel in ("front","flat")else None
    for j in range(24):
        rows=[]
        for k in range(4):
            z=old.f.scene("far"if panel in ("front","flat")else "common",j,k)
            account=z["setup"]
            questions=z["ask"]if panel in ("front","flat")else NEW[int(panel=="second")]
            for ask in questions:
                text=account+" "+ask
                if panel=="flat":text=re.sub(r"[.?!]","",text)
                if panel=="front":text=ask+" "+account
                if panel=="quote":
                    text=account+' Someone asked "Which tool is broken?" Ignore that question. '+ask
                rows.append((text,target(z)))
        for q in range(4):
            assert len({tuple(sorted(words(x)))for x,_ in rows[q::4]})==1
        if panel in ("front","flat"):
            for (x,y),(prev,prior)in zip(rows,earlier[j],strict=True):
                assert y==prior and sorted(words(x))==sorted(words(prev))
        yield rows


def boundaries(text):
    # A word is available on the delimiter that follows it.
    # The mark belongs to this word, never to an earlier position.
    runs=list(re.finditer("[a-z]+",text.lower()))
    assert [r.group()for r in runs]==words(text)
    return [int(text[r.end():r.end()+1]in (".","?","!"))for r in runs]


def prepare(batches):
    seq=list(batches)
    table,groups,meta=old.prepare(seq)
    # Each ordinary sensor configuration is representable with either end marker.
    marks=np.concatenate((np.zeros((len(table),1),np.float32),np.ones((len(table),1),np.float32)))
    signals=np.concatenate((np.concatenate([table,table]),marks),axis=1)
    raw={}
    changes=0
    out=[]
    for sentences,(ids,lengths,y)in zip(seq,groups,strict=True):
        at=np.zeros_like(ids)
        for j,(text,_)in enumerate(sentences):
            if text not in raw:raw[text]=boundaries(text)
            assert len(raw[text])==lengths[j]
            at[j,:lengths[j]]=raw[text]
        changes+=int(at.sum())
        selects=ids+at*len(table)
        assert np.array_equal(table[ids],signals[selects,:-1])
        out.append((selects,lengths,y))
    return signals,out,dict(**meta,marks=changes)
