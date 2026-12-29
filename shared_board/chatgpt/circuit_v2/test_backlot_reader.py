"""CSP, masked comparison, matched visits and switching gains/losses on the local page."""
from pathlib import Path
import base64,copy,hashlib,json,re,subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backlot_reader as view
from test_forestage_reader import fixture

CHECK=r"""
const assert=require("node:assert/strict"),vm=require("node:vm")
const html=require("node:fs").readFileSync(0,"utf8")
const make=()=>({children:[],className:"",setAttribute(k,v){this[k]=v},appendChild(c){this.children.push(c)},replaceChildren(){this.children=[]}})
const ids=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(v=>[v[1],make()]))
const panels=[...html.matchAll(/<option value="([a-z_]+)"/g)].map(m=>m[1])
assert.equal(panels.length,14)
ids.panel.value=panels[0]
ids.pairing.value="0"
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1]
const data=JSON.parse(atob(code.match(/atob\("([^"]+)"\)/)[1]))
vm.runInNewContext(code,{atob,document:{getElementById:k=>ids[k],createElement:make}},{timeout:5000})
assert.equal(ids.tools.children.length,12)
let checked=0
for(let t=0;t<4;t++){
 ids.pairing.value=String(t)
 ids.pairing.onchange()
 assert.equal(ids.overall.hidden,true)
 const arms=data.orders[t].map(k=>data.models[k])
 const isBefore=m=>t<2?m.arm==="compact":m.stage==="early"
 const before=arms.find(isBefore),after=arms.find(m=>!isBefore(m))
 assert.ok(before&&after)
 for(const p of panels){
   ids.panel.value=p;ids.panel.onchange()
   ids.tools.children[0].onclick()
   if(ids.which.textContent.includes("Request 2 of "))ids.pair.onclick()
   const change=before.rows[p].map((m,k)=>after.rows[p][k].whole-m.whole)
   for(let k=0;k<24;k++){
     assert.equal(ids.overall.hidden,true)
     assert.equal(ids.ask.textContent,data.world[p][k].ask)
     assert.equal(ids.spread.children.length,2)
     for(let n=0;n<2;n++){
       const section=ids.spread.children[n]
       assert.equal(section.children[0].children[0].textContent,"Writer "+(n===0?"A":"B"))
       const prose=section.children.find(c=>c.className.startsWith("story"))
       assert.equal(prose.textContent,arms[n].rows[p][k].reply||"No reply")
       checked++
     }
     ids.reveal.onclick()
     assert.equal(ids.results.children.length,2)
     for(let n=0;n<2;n++){
       const counts=ids.results.children[n].children
       assert.ok(counts[0].textContent.includes(arms[n].stage==="late"?"2,560":"640"))
       assert.equal(counts[1].textContent,arms[n].rows[p].filter(v=>v.whole).length+"/24")
     }
     ids.reveal.onclick()
     ids.next.onclick()
   }
   ids.reveal.onclick()
   let j=0
   for(const [name,sign]of [["better",1],["worse",-1]]){
     const n=change.filter(v=>v===sign).length
     assert.equal(ids[name].disabled,!n)
     if(n){
       do{j=(j+1)%24}while(change[j]!==sign)
       ids[name].onclick()
       assert.ok(ids.which.textContent.startsWith("Request "+(j+1)+" of "))
     }
   }
   ids.reveal.onclick()
   ids.different.onclick()
 }
 ids.reveal.onclick()
}
assert.equal(checked,2688)
console.log(checked,"displayed histories across four masked comparisons, controls and gains checked")
"""


def check(body):
    s=body.decode()
    script,=re.findall(r"<script>(.*?)</script>",s,re.S)
    digest=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'"in s and "default-src 'none'"in s
    assert all(term not in s for term in ("fetch(","https:","http:","localStorage","innerHTML","__DATA__"))
    subprocess.run(["node","-e",CHECK],input=body,timeout=45,check=True)


def exercise():
    original=fixture().decode()
    packed,=re.findall(r'atob\("([A-Za-z0-9+/=]+)"\)',original)
    first=json.loads(base64.b64decode(packed,validate=True))
    second=copy.deepcopy(first)
    for a in second["models"].values():
        for g in a["rows"].values():
            for r in g:
                r["whole"]=1-r["whole"]
                r["reply"]+=" late"
    check(view.content(first,second))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==1:exercise()
    else:
        p,s=view.page(Path(sys.argv[1]),int(sys.argv[2]))
        assert p.resolve()==p and p.read_bytes()==s
        check(s)
