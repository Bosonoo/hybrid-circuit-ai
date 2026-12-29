"""Validate hashes, all choices, and the local reader controls without a live desktop."""
from pathlib import Path
import base64,hashlib,json,re,sys,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_reader as view

CHECK=r"""
const assert=require('node:assert/strict'), vm=require('node:vm')
const html=require('node:fs').readFileSync(0,'utf8')
const mock=()=>({children:[],setAttribute(k,v){this[k]=v},appendChild(c){this.children.push(c)},replaceChildren(){this.children=[]}})
const ids=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],mock()]))
const panels=[...html.matchAll(/<option value="([^"]+)"/g)].map(m=>m[1])
assert.equal(panels.length,14)
ids.panel.value=panels[0]
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1]
const data=JSON.parse(atob(code.match(/atob\("([^"]+)"\)/)[1]))
const doc={getElementById:k=>ids[k],createElement:mock}
vm.runInNewContext(code,{document:doc,atob},{timeout:3000})
assert.equal(ids.tools.children.length,12)
let total=0
for(const panel of panels){
 ids.panel.value=panel
 ids.panel.onchange()
 for(let i=0;i<12;i++){
  ids.tools.children[i].onclick()
  for(let side=0;side<2;side++){
   const caseNo=2*i+side
   assert.equal(ids.ask.textContent,data.world[panel][caseNo].ask)
   assert.equal(ids.spread.children.length,2)
   assert.equal(ids.overall.hidden,true)
   for(let n=0;n<2;n++){
    const section=ids.spread.children[n]
    assert.equal(section.children[0].children[0].textContent,'Writer '+(n===0?'A':'B'))
    const written=section.children.find(v=>v.className.startsWith('story'))
    assert.equal(written.textContent,data.models[data.order[n]].rows[panel][caseNo].reply||'No reply')
    total++
   }
   ids.reveal.onclick()
   assert.equal(ids.overall.hidden,false)
   assert.equal(ids.results.children.length,2)
   for(let n=0;n<2;n++){
     const count=data.models[data.order[n]].rows[panel].filter(v=>v.whole).length
     assert.equal(ids.results.children[n].children[1].textContent,count+'/24')
   }
   ids.reveal.onclick()
   ids.pair.onclick()
  }
 }
 ids.different.onclick()
 ids.next.onclick()
 ids.previous.onclick()
 ids.tools.children[0].onclick()
 if(ids.which.textContent.includes('Request 2 of '))ids.pair.onclick()
}
assert.equal(total,672)
console.log('Checked all',total,'histories, masked display, reveals and switches')
"""


def check(body):
    s=body.decode()
    script,=re.findall(r"<script>(.*?)</script>",s,re.S)
    digest=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'"in s and "default-src 'none'"in s
    assert not any(z in s for z in ("http:","https:","innerHTML","fetch(","localStorage","__DATA__"))
    data,=re.findall(r'atob\("([A-Za-z0-9+/=]+)"\)',script)
    packet=json.loads(base64.b64decode(data,validate=True))
    assert set(packet["models"])==set(view.ARMS)==set(packet["order"])
    assert len(packet["world"])==14
    for g in packet["models"].values():
        assert set(g["rows"])==set(packet["world"])
        for p,b in g["rows"].items():
            assert len(b)==24
            for r in b:assert len(r["review"])==(0 if p.endswith(("_cancel","_impossible"))else 5)
    subprocess.run(["node","-e",CHECK],input=body,timeout=30,check=True)


def fixture():
    labels={k+"_"+p:make(p)for k,groups,make in (("new",view.NEW,view.tests),("study",view.PANELS,view.play))
            for p in groups}
    scenes={k:[dict(start=q["start"],ask=q["ask"],later=q["later"],tool=q["role"][0])for q in seq]
            for k,seq in labels.items()}
    data={}
    for a in view.ARMS:
        table={}
        for p in labels:
            off=p.endswith(("_cancel","_impossible"))
            table[p]=[dict(entry="",reply=""if off else f"<b>{a} {j}</b>",later="abc",
                      ready=1,bad=0,quiet=int(off),echo=0,whole=int(j%2),follow=1,
                      review=""if off else "11110",end=1)for j in range(24)]
        data[a]=dict(arm=a,exam="test",rows=table)
    return view.content(dict(seed=1,models=data,order=view.ARMS,world=scenes))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==1:check(fixture())
    else:
        p,body=view.page(Path(sys.argv[1]),int(sys.argv[2]))
        assert p.resolve()==p and body==p.read_bytes()
        check(body)
