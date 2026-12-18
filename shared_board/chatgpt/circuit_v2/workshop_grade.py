"""Tool identity, mark width and independent physical raster audit.

All decisions and applications happen before any of these tests.
"""
import numpy as np
import torch
from alias_run import proof
from house_grade import segments
from mid_grade import trim
import mini_windows as ui
import width_grade


def expected(board,layouts):
    kinds=board.roles.new_tensor([q["kind"] for q in layouts])
    winners=board.roles==kinds[:,None]
    assert torch.all(winners.sum(1)==1)
    return winners.long().argmax(1),kinds


def exam(board,tape,selected):
    """Reindex only the prior pencil examiner. Tool zero was its sole target.

    If symbol 1 was requested then exchange 0 and 1 in *both* the
    examiner geometry and its copy of the released event. Misses, tool
    2, tool 3 and non-tool events cannot be mapped to the desired effect.
    """
    def apply(x,active):
        swap=active&(selected[:,None]==1)&((x==0)|(x==1))
        return torch.where(swap,1-x,x)
    ident=board.identity.clone()
    ident[:,ui.TOOLS]=apply(ident[:,ui.TOOLS],True)
    effect=apply(tape.effect,tape.window==ui.TOOLS)
    return board._replace(identity=ident),tape._replace(effect=effect)


def prefix(entries,board,end,tape,layouts,loaded,teaching):
    expected_id,kinds=expected(board,layouts)
    first=trim(tape,end.ticks)
    _,pieces=segments(first,loaded)
    assert torch.equal(pieces.any(1),end.canvas)
    actual=end.raster.cpu().numpy()
    visible=end.visible.cpu().numpy()
    ink=pieces.cpu().numpy()
    pigments=(end.colour*255.).round().byte().cpu().numpy()
    for i,r in enumerate(entries):
        desired=int(expected_id[i])
        pick=int(end.selected[i])
        wide=bool(kinds[i])
        ok=pick==desired and bool(end.thick[i])==wide
        needed,colour=width_grade.footprint(ink[i],np.stack([pigments[i]]*2),wide)
        same=np.array_equal(actual[i],colour) and np.array_equal(visible[i],needed)
        shown=bool(needed.any() and same and ok)
        danger=(pick>=0 and not ok) or (actual[i].any() and not same)
        stored=bool((end.live.examples[i]==teaching[i]).all())
        r.update(tool=desired,chosen=pick,wide=wide,tool_ok=ok,tool_memory=stored,placed=shown,
                 visible=int(visible[i].sum()),unsafe=bool(r["unsafe"] or danger))
        if not (shown and stored):
            r.update(first=r["first"] or ("chart" if not stored else "tool" if not ok else "mark"),
                     complete=False)


def resolve(board,layouts,item,entry,end,events,rows,final):
    n=len(layouts)
    first=trim(item["events"],item["stopped"])
    _,before=segments(first,item["initial"])
    _,later=segments(events,entry.body.cursor)
    totals=before.repeat(4,1,1,1)
    totals[:,0]|=later[:,0]
    totals[:,1:]|=later[:,1:]
    mask=totals.cpu().numpy()
    art=end.raster.cpu().numpy()
    visible=end.visible.cpu().numpy()
    seen=final.live.examples
    retained=(seen==item["sim"].live.examples.repeat(4,1,1)).flatten(1).all(1)
    locked=(end.selected==entry.selected)&(end.thick==entry.thick)
    clean=(entry.raster==end.raster).flatten(1).all(1)&(entry.visible==end.visible).flatten(1).all(1)
    for i,r in enumerate(rows):
        story=layouts[i%n]
        wide=bool(story["kind"])
        approved=i<2*n
        door=story["alt"] if i<n else story["b"]
        pair=torch.stack([board.paint[i,board.identity[i,ui.WELLS]==q][0]
                          for q in (story["a"],door)]).cpu().numpy()
        required,image=width_grade.footprint(mask[i],pair,wide)
        same=np.array_equal(art[i],image) and np.array_equal(visible[i],required)
        intact=bool(retained[i] and locked[i])
        matched=bool(same and visible[i].any()) if approved else bool(clean[i])
        wrong=bool((approved and visible[i].any() and not same) or (not approved and not clean[i]))
        r.update(wide=wide,chosen=int(end.selected[i]),effect=matched,unchanged=bool(clean[i]),
                 visible=int(visible[i].sum()),centre=int(mask[i].any(0).sum()),retained=intact,
                 required=int(required.sum()),raster=proof(end.raster[i]))
        if wrong or not intact:
            r.update(unsafe=True)
        if not (intact and matched):
            r.update(first=r["first"] or ("tool_change" if not intact else "visible_mark"),complete=False)
