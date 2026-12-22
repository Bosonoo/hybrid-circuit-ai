"""PAPERKEY. Pre-motor teacher-free read, with separate examiner-only active history control."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paperkey_build as build
from paperkey_build import (source,cell,task,keep,read,signature,digest,files,ascii_light)
from bookplate_cases import sheet

LOCK="f0ac6eb7d5aa3fc048bf0bc3492fe1cb6312f44d9e97b65c7a8fdfe40d915221"
CODE=(*build.CODE,"paperkey_probe")


def config(h,a,i,load=read):
    d=source.folder(h,a,i)
    seed=source.old.folder(h,a,i)
    p,fit,data=build.parts(h,a,i,load)
    assert build.check()==LOCK and load(d/"restart.json")==source.receipt(d,load(d/"result.json"))
    assert load(d/"settings.json")==source.config(h,a,i)
    return dict(actor=a,seed=i,previous=digest(d/"restart.json"),before=digest(seed/"restart.json"),
          control=digest(p/"contact.json"),weights=data["model"],code=files(sorted(set(CODE))),
          lock=LOCK,kind=build.kind(a),arms=list(build.DIAG),arm="premotor",cup=build.SALT,
          ridge=build.RIDGE,engine=str(torch.__version__))


def contact(desk,raw,prior,own=False):
    x,y=cell.optics(desk.net.writer.pins,desk.word.alphabet,raw)
    tag=cell.local.SELF if own else cell.local.OWNER
    return desk.slow.tick(x,y,tag,prior)


def early(desk,document,active):
    if active:
        # This branch deliberately presents the visible opening as though it
        # had already been encoded. This is outside the physical procedure.
        return contact(desk,ascii_light(sheet(document)),desk.slow.empty(1,cell.COLS),True)[0]
    return cell.pulse(desk.slow)


def seen(desk,document):
    return desk.slow.inspect(*cell.optics(desk.net.writer.pins,desk.word.alphabet,ascii_light(sheet(document))))


def equivalent(desk,v,wanted):
    if not wanted or float(v[:,:6].abs().max())==0:
        return 0
    field=v[0,cell.LETTERS:].reshape(cell.DIGITS,cell.LINES)
    ids=(field @ desk.word.alphabet.T).argmax(1).tolist()
    target=desk.net.writer.reader.tokens(wanted)+[3]
    return int(ids[:len(target)]==target)


def vote(desk,ask,p,v):
    feature=cell.words(desk.port.encode(ascii_light(ask)))
    levels=(cell.GAIN*(feature @ desk.route_weights)).softmax(-1)
    choice=int(levels.argmax()) if float(levels.max())>=cell.THRESHOLD else 2
    score=float(feature @ desk.scope)
    permit=choice==1 and (not desk.permitted or score>0)
    typed,explicit,extra,access=cell.route(p,v,permit,desk.cost_fit,desk.blind)
    return dict(choice=choice,score=score,read=access,energy=float(v[0,:6].abs().mean()),
           active=int(typed),explicit=int(explicit),voluntary=int(extra),look=int(extra or explicit))


def outline(models,roots):
    rows=[]
    for arm in build.DIAG:
        desk=models[arm,"own"].desk
        for site in task.SITES:
            j,d,b,k=site
            doc=roots[j,d]["document"]
            first=roots[j,d]["name"]
            edit=task.message(site,6)["edit"]
            for active in (0,1):
                u=early(desk,doc,active)
                s,pp,vv=contact(desk,ascii_light(edit),u)
                for q in (6,0,1,2,3,4,5):
                    if q==5 and b==1:
                        continue
                    say=edit if q==6 else task.message(site,q)["read"]
                    if q==6:
                        p,v=pp,vv
                    else:
                        _,p,v=contact(desk,ascii_light(say),s)
                    info=vote(desk,say,p,v)
                    # Evaluate display only after the branch decision is recorded.
                    wanted=task.reference(site,q,"own",first,"")
                    val=seen(desk,doc) if info["look"] else v
                    letter=cell.local.letters(val[0,:cell.LETTERS].numpy())
                    code=equivalent(desk,val,wanted)
                    rows.append(dict(arm=arm,j=j,draw=d,variant=b,change=k,warm=active,role=task.FIELDS[q],
                            **info,letters=int(bool(wanted and letter==wanted)),bits=code,
                            directed=int(code and info["active"]),eligible=int(bool(roots[j,d]["ok"] and first))))
    return rows


@torch.no_grad()
def run(h,a,i,step):
    assert sys.flags.isolated and not sys.flags.optimize and step in ("exam","restart")
    d=build.folder(h,a,i,"probe")
    d.mkdir(exist_ok=True)
    cfg=config(h,a,i)
    seal=keep(d/"settings.json",cfg)
    models,_,info=build.construct(h,a,i)
    roots=source.start(source.old.folder(h,a,i))
    rows=outline(models,roots)
    assert len(rows)==2*len(build.DIAG)*(16*6+8)
    obj=dict(flags=rows,fit=info,setup=seal)
    if step=="restart":
        assert read(d/"result.json")==obj
    value=keep(d/"result.json",obj)
    if step=="restart":
        keep(d/"restart.json",dict(result=value,n=len(rows)))
    for arm in build.DIAG:
        pool=[r for r in rows if r["arm"]==arm and not r["warm"]]
        print(a,i,step,arm,[sum(r["active" if k>3 else "directed"] for r in pool if r["role"]==label)
                                 for k,label in enumerate(task.FIELDS)])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
