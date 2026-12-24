"""Same 144 written visits and old tasks. Separate roles and event gains."""
from writelink_totals import SETS,METRICS,table,OLD,select

ARMS=("linked","twice","once","plain","gru")


def compare(t,i,arms):
    p={(q["arm"],q["form"]):q for q in t["panels"]if q["seed"]==i}
    old={q["arm"]:q for q in t["skills"]if q["seed"]==i}
    r={(a,k):{(x["j"],x["d"]):x for x in select(t,"items",i,a)if x["form"]==k}for a,k in p}
    if "twice"not in arms:return
    choices=[(a,f,f)for a in arms if a!="twice"for f in SETS]+[("twice","return","transfer")]
    for a,f,g in choices:
        now=r["twice",f]
        before=r[a,g]
        assert now.keys()==before.keys()
        def change(m,n):
            return sum(now[j][m]==n and before[j][m]==1-n for j in now)
        same=sum(now[j]["fingerprint"]==before[j]["fingerprint"]for j in now)
        t["contrast"].append(dict(seed=i,against=a,form=f,other=g,same=same,fix=change("event",1),
            spoil=change("event",0),more=change("role",1),less=change("role",0),
            recovered=change("name",1),lost=change("name",0)))
    if len(arms)!=len(ARMS):return
    def diff(field,other="linked",form="return"):
        return p["twice",form][field]-p[other,form][field]
    x=p["twice","return"]
    loss0=min(diff("event",form=q)for q in SETS[:2])
    loss1=min(diff("name",form=q)for q in SETS)
    old_gap=min(old["twice"][k]-old["linked"][k]for k in OLD[:3])
    silent=old["twice"]["stop"]-old["linked"]["stop"]
    transfer=x["role"]-p["twice","transfer"]["role"]
    gain=diff("event")
    one=diff("event","once")
    plain=diff("event","plain")
    reuse=max(round(1e6*(p["twice",f]["copied"]/max(1,p["twice",f]["lines"])-
                          p["linked",f]["copied"]/max(1,p["linked",f]["lines"])))for f in SETS)
    novel=diff("event",form="far")
    passed=int(x["event"]>=24 and gain>=4 and novel>=4 and one>=4 and plain>=2 and x["complete"]>=12 and
               transfer>=4 and min(diff("event",form="common"),loss1,old_gap)>=-1 and silent>=0 and reuse<=30000)
    t["decision"].append(dict(seed=i,events=x["event"],complete=x["complete"],gain=gain,one=one,plain=plain,
         gru=diff("event","gru"),transfer=transfer,immediate=loss0,name=loss1,old=old_gap,stop=silent,
         return_role=diff("role"),common_role=diff("role",form="common"),novel=novel,reuse_ppm=reuse,
         familiar=diff("event",form="common"),passed=passed))
