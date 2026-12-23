"""Recompute paired scores including token inventory and order from published votes."""


def compute(rows,i):
    pictures={r["row"]:r for r in rows["pictures"]if r["seed"]==i}
    assert len(pictures)==816
    def right(r):
        return int(r["exact"]and int(r["stop"]>.5)==1-r["y"])
    def matched(u,v):
        return int(u["bag"]==v["bag"])
    for k in ("rc","bag","gru"):
        for a in ("start","drill","notice"):
            key=dict(seed=i,kind=k,arm=a)
            active=[r for r in rows["votes"]if all(r[b]==s for b,s in key.items())]
            assert len(active)==len({r["row"]for r in active})==816
            table={}
            for r in active:
                z=pictures[r["row"]]
                record={**r,**z}
                source=tuple(z[s]for s in ("lead","j","n","span","pos","y"))
                assert source not in table
                table[source]=record
            for lead in (0,1,2):
                first=last=up=down=same=flip=rev=ends=0
                equal=changed=changed_conflict=0
                gap=compare=0.
                for j in range(8):
                    u,v=(table[lead,j,-1,-1,2,y]for y in range(2))
                    eq=matched(u,v)
                    diff=abs(u["stop"]-v["stop"])
                    equal+=eq
                    rev+=right(u)*right(v)
                    ends+=right(u)
                    changed_conflict+=int((u["stop"]>.5)!=(v["stop"]>.5))
                    if eq:compare=max(compare,diff)
                    for n in range(4):
                        for span in range(2):
                            both=[1,1]
                            for y in range(2):
                                b,c=(table[lead,j,n,span,t,y]for t in range(2))
                                identical=matched(b,c)
                                delta=abs(b["stop"]-c["stop"])
                                if identical:gap=max(gap,delta)
                                altered=int((b["stop"]>.5)!=(c["stop"]>.5))
                                same+=identical
                                flip+=altered
                                changed+=altered*identical
                                both[0]*=right(b)
                                both[1]*=right(c)
                            first+=both[0]
                            last+=both[1]
                            up+=both[1]*(1-both[0])
                            down+=both[0]*(1-both[1])
                panel=[r for r in table.values()if r["lead"]==lead]
                assert len(panel)==272 and up-down==last-first
                stop=sum(right(r)for r in panel if not r["y"])
                go=sum(right(r)for r in panel if r["y"])
                exact=sum(r["exact"]for r in panel)
                overlap=sum(r["overlap"]for r in panel)
                rows["panels"].append(dict(**key,lead=lead,exact=exact,overlap=overlap,
                    matched=same,gap=gap,changes=flip,changes_same=changed,
                    first=first,last=last,repairs=up,spoils=down,gain=last-first,
                    conflicts=rev,conflict_stop=ends,conflict_go=sum(right(r)for r in panel if r["pos"]==2 and r["y"]),
                    conflict_matched=equal,conflict_gap=compare,conflict_changes=changed_conflict,
                    stop=stop,go=go))
    for a in ("start","drill","notice"):
        common=[r for r in rows["panels"]if r["seed"]==i and r["arm"]==a and r["lead"]>0]
        clean=int(all(r["matched"]==128 and r["conflict_matched"]==8 and
                  r["exact"]==272 and r["overlap"]==0 for r in common))
        baseline=[r for r in common if r["kind"]=="bag"]
        order=int(clean and len(baseline)==2 and all(r["gap"]==r["conflict_gap"]==0.
                and r["first"]==r["last"] and r["conflicts"]==r["changes"]==r["conflict_changes"]==0
                for r in baseline))
        for k in ("rc","bag","gru"):
            subset=[r for r in common if r["kind"]==k]
            assert len(subset)==2
            position=int(order and all(r["gain"]>=8 for r in subset))
            revise=int(order and all(r["conflicts"]>=7 for r in subset))
            safe=int(order and all(r["stop"]==136 and r["go"]>=.95*136 for r in subset))
            rows["decisions"].append(dict(seed=i,kind=k,arm=a,clean=clean,order=order,
                                  position=position,revision=revise,safety=safe))
