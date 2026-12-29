"""Static and negative checks for the offline batch verifier. No model or private files."""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))


def body(file):
    source=(Path(__file__).resolve().parent/file).read_text("utf8")
    tree=ast.parse(source)
    f,=[node for node in tree.body if isinstance(node,ast.FunctionDef)and node.name=="validated"]
    return f,ast.get_source_segment(source,f)


def fixture(fn,fresh,bad):
    calls=[]
    world=[dict(key="x",turns=[[0,"a"],[0,"b"]])for j in range(5)]
    def pin(a):return hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()
    def code():
        calls.append(1)
        return dict(files=int(bad=="move"and len(calls)>1))
    def sealed(k):
        n,reverse=k
        def miss(q):return bad==q and n==2
        u=dict(facts=pin(world[n]),snapshot=n,history=[dict(query=pin("a"),reply=dict(state="h")),
                       dict(query=pin("b"),before="h")])
        z=dict(code=dict(files=0),package="example",i=1,course="opening",arm="joint",n=n,actor="abc",value=u)
        if miss("actor"):z["actor"]="changed"
        if miss("source"):z["code"]["files"]=1
        if miss("origin"):z["package"]="unknown"
        if miss("reverse")and reverse:z["n"]=-1
        if miss("state"):u["history"][1]["before"]="start"
        if miss("input"):u["history"][0]["query"]=pin("z")
        if miss("facts"):u["facts"]="x"
        if miss("checkpoint"):u["snapshot"]=-1
        return dict(seconds=1.,proof=z,digest=pin(z))
    namespace=dict(folder=lambda h,i:None,proof=lambda h,i:dict(cfg=dict(parent="example")),
          cases=SimpleNamespace(deck=lambda i:world),pin=pin,sha=lambda x:x,
          path=lambda d,c,a,n,p:(n,p),snapshot=lambda d,c,a,n:n,code=code,sealed=sealed,
          compare=lambda *a:None)
    # Parse just the local verifier, omitting the unrelated torch and model imports.
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"<batch fixture>","exec"),namespace)
    try:out=namespace["validated"](None,1,"opening","joint")
    except AssertionError:
        if not bad:raise
        return None
    assert not bad and len(calls)==(5 if fresh else 2)
    return out


def test():
    f,s=body("proscenium_run.py")
    g,t=body("proscenium_batch.py")
    norm=t.replace("    reference=code()\n","").replace("    assert code()==reference\n","")
    assert ast.dump(ast.parse(norm.replace('z["code"]==reference ','z["code"]==code()')).body[0])==ast.dump(f)
    assert fixture(f,True,None)==fixture(g,False,None)
    for bad in ("move","actor","source","origin","reverse","state","input","facts","checkpoint"):
        assert fixture(f,True,bad)==fixture(g,False,bad) is None
    print("PROSCENIUM report batch. Same comparison tree, same five histories, nine rejected corruptions.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
