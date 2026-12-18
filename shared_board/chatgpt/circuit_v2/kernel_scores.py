"""Recount aperture-only comparisons, including unread and discarded ink."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def emit():
    fits=[]
    panels=[]
    overview=[]
    errors=[]
    for file in sorted(report.DATA.glob("v2kernel*/kernel.json")):
        r=read(file)
        assert r["verified"] and not r["neutral"] and not r["os_input"] and not r["usd"]
        dims=r["dimensions"]
        fits.append(dict(run=file.parent.name,**report.subset(r,"seed stage checkpoint sha256 source checkpoint_parent updates lines marks width study ridge"),
                    rms125=r["rms"][0],rms150=r["rms"][1],live=sum(dims["state"].values()),
                    **report.subset(dims,"active_legacy stored additions trainable")))
    for file in sorted(report.DATA.glob("v2kernelprobe*/compare.json")):
        r=read(file)
        assert r["privileged"] and not r["os_input"] and not r["usd"]
        base=dict(run=file.parent.name,**report.subset(r,"seed stage checkpoint origin"))
        conditions=set()
        for z in r["rows"]:
            meta=dict(**base,**report.subset(z,"font faint light k method"))
            conditions.add((z["font"],z["faint"],z["light"],z["k"],z["method"]))
            assert z["aperture_delta"]<.00001
            assert z["ink"]["n"]+z["blank"]["n"]==48*r["n"]
            passed=True
            for key in ("ink","blank"):
                a=z[key]
                assert a["after"]==a["before"]+a["gained"]-a["lost"]
                assert 0<=a["after"]<=a["n"]
                passed=passed and a["after"]>=.99*a["n"]
            assert sum(x[1] for x in z["errors"])==48*r["n"]-z["ink"]["after"]-z["blank"]["after"]
            if z["method"] in ("nearest","bilinear"):
                passed=passed and not z["ink"]["lost"]
            assert passed==z["passed"]
            panels.append(dict(**meta,**report.subset(z,
                "passed rms before pressure drive minimum maximum peak aperture_delta digest"),
                **{k+"_"+j:z[k][j] for k in ("ink","blank") for j in ("n","before","after","lost","gained")}))
            for idx,bad,count in z["errors"]:
                errors.append(dict(**meta,symbol=idx,bad=bad,n=count))
        assert len(conditions)==len(r["rows"])==108
        for faces in ((0,1),(2,)):
            for k,m in sorted({(z["k"],z["method"]) for z in r["rows"]}):
                a=[z for z in r["rows"] if z["font"] in faces and z["method"]==m and z["k"]==k]
                overview.append(dict(**base,unseen_font=faces==(2,),k=k,method=m,panels=len(a),
                    passed=sum(x["passed"] for x in a),
                    **{v:sum(x[v] for x in a)/len(a) for v in ("before","rms","drive","pressure")},
                    **{v+"_"+j:sum(x[v][j] for x in a) for v in ("ink","blank")
                       for j in ("n","before","after","gained","lost")}))
    for k,data in (("fits",fits),("methods",overview),("panels",panels),("errors",errors)):
        if data:
            report.output("kernel_"+k+".csv",data)


if __name__=="__main__":
    emit()
