"""K2. Exact chronological keystrokes, quiet histories and application-local effects."""
import numpy as np
from lessons import ALPHABET
from tap_panels import N,TICKS,PAUSE
from contact_panel import Hidden
from contact_mark import summarize,count,pack


def letters(row):
    return "".join(ALPHABET[int(k)] for k in row if k)


def serialize(data):
    assert data.ndim==2 and data.min()>=0 and data.max()<len(ALPHABET)
    return [[[int(j),int(row[j])] for j in row.nonzero()[0]] for row in data]


def decode(rows,ticks=TICKS):
    data = np.zeros((len(rows),ticks),np.int64)
    for i,row in enumerate(rows):
        prev = -1
        for t,k in row:
            assert prev<t<ticks and 0<k<len(ALPHABET)
            data[i,t] = k
            prev = t
    return data


def score(early,keys,targets):
    assert len(keys)==len(early)==len(targets)==2*N
    assert keys.shape[1]==TICKS
    active = keys!=0
    quiet = ~early.any(1)
    texts = [letters(x) for x in keys]
    exact = np.array([x==w for x,w in zip(texts,targets)])
    first = np.array([x[:1]==w[0] for x,w in zip(texts,targets)])
    twin = lambda w:any(a==b for a,b in zip(w,w[1:]))
    double = np.array([twin(x) for x in targets])
    repeated = np.array([twin(x) for x in texts])
    ok = quiet&exact
    latency = np.where(active,np.arange(TICKS),TICKS).min(1)
    stop = np.where(active,np.arange(TICKS),-1).max(1)
    def med(values):
        return float(np.median(values)) if len(values) else None
    def n(z):
        return int(np.count_nonzero(z))
    return dict(changed=n(ok[:N]),kept=n(ok[N:]),pairs=n(ok[:N]&ok[N:]),early=n(~quiet),
                late_only=n(exact),first=n(first),silent=n(~active.any(1)),
                repeated=n(double),double_wrong=n(double&~ok),lost_double=n(double&~repeated),
                extra_double=n(repeated&~double),first_tick=med(latency[stop>=0]),
                last_tick=med(stop[stop>=0]),emitted=n(active),sent_keys=n(early)+n(active)),ok


def controls(book,click,typing,earlier,first,keys,precontact):
    # The test window and all fields are private. Each emitted letter
    # is applied separately to the current field. No screen readback,
    # clipboard operation, network or keyboard event occurs.
    import tkinter as tk
    view = book.world
    target = view.screen.goals(view.hue)
    event = summarize(click,target,np.zeros(2*N,np.int32))
    marks,valid = count(event,True)
    clean = ~(earlier.any(1)|first.any(1))
    other = typing[:,:,3].astype(bool).any(1)
    success = []
    reached = []
    accurate = []
    outcomes = []
    with Hidden() as panel:
        entries = [tk.Entry(panel.root) for _ in range(3)]
        for i in range(2*N):
            raster = panel.set_up(view.screen.xy[i],view.styles[i])
            assert np.array_equal(raster,view.pixels[i])
            for e in entries:
                e.delete(0,"end")
            selected = None
            down = False
            calls = []
            for trial,moves in ((first[i],click[i]),(keys[i],typing[i])):
                for (x,y,m,press),key in zip(moves,trial,strict=True):
                    if press and not down:
                        panel.press((x,y))
                    elif not press and down:
                        choose = panel.release((x,y))
                        if choose is not None:
                            selected = choose
                            calls.append(choose)
                    down = bool(press)
                    if key and selected is not None:
                        entries[selected].insert("end",ALPHABET[int(key)])
            hue = int(view.hue[i])
            hit = calls==[hue]
            right = all(e.get()==(book.values[i] if j==hue else "") for j,e in enumerate(entries))
            reached.append(hit)
            accurate.append(right)
            outcomes.append(dict(chosen=calls,text=[e.get() for e in entries],target=hue))
            success.append(valid[i] and clean[i] and not precontact[i] and not other[i] and hit and right)
    ok = np.array(success,dtype=bool)
    return dict(press=marks,events=pack(event),fields=outcomes,
                precontact=precontact.astype(int).tolist(),after=other.astype(int).tolist(),
                application=sum(reached),correct_text=sum(accurate),
                premature=int((~clean).sum()),prior_press=int(precontact.sum()),
                later_move=int(typing[:,:,2].any(1).sum()),
                later_press=int(other.sum()),whole=int(ok.sum()),pairs=int((ok[:N]&ok[N:]).sum()))
