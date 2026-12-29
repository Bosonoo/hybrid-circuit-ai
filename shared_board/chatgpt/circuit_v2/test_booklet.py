"""Offline BOOKLET test. Exercise every page, filter and turn without external access."""
from pathlib import Path
import base64, hashlib, json, sys, re, subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import booklet as b
JS=r"""
const vm=require("node:vm"),assert=require("node:assert/strict");
const html=require("node:fs").readFileSync(0,"utf8");
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const element=(tag)=>({tag,children:[],setAttribute(k,v){this[k]=v},
 appendChild(v){this.children.push(v)},replaceChildren(){this.children=[]}});
const ids=Object.fromEntries([...html.matchAll(/ id="([a-z]+)"/g)].map(q=>[q[1],element("div")]));
const context=vm.createContext({document:{getElementById:k=>ids[k],createElement:element},atob});
vm.runInContext(code,context,{timeout:5000});
const data=JSON.parse(atob(code.match(/atob\("([^"]+)"\)/)[1]));
const flat=n=>[n.textContent||"",...n.children.flatMap(flat)];
let total=0;
for(const [i,p] of Object.keys(data.panels).entries()){
 ids.tabs.children[i].onclick();
 const all=data.panels[p];
 const complete=all.map(x=>x.versions.map(y=>y.complete));
 const stats=ids.stats.children;
 for(let k=0;k<2;k++)assert.equal(stats[k].children[1].textContent,complete.filter(row=>row[k]).length+" / "+all.length);
 const groups=[all,...[[0,1],[1,0],[1,1],[0,0]].map(v=>all.filter((x,n)=>complete[n].every((k,t)=>Number(k)===v[t])))];
 assert.equal(groups.slice(1).flat().length,all.length);
 groups.forEach((filtered,j)=>{
    ids.filter.value=String(j);ids.filter.onchange();
    assert.equal(ids.cases.children.length,filtered.length);
    assert.equal(ids.view.hidden,!filtered.length);
    if(!filtered.length)return;
    ids.cases.children[0].onclick();
    ids.back.onclick();
    assert.equal(ids.choice.value,String(filtered.length-1));
    ids.next.onclick();assert.equal(ids.choice.value,"0");
    filtered.forEach((v,k)=>{
       if(k%2){ids.choice.value=String(k);ids.choice.onchange()}else ids.cases.children[k].onclick();
       assert.equal(ids.pairs.children.length,2);
       assert.equal(ids.turns.children.length,v.versions[0].items.length);
       v.versions.forEach((r,c)=>{
          const text=flat(ids.pairs.children[c]);
          assert(text.includes(r.complete?"Complete":"Incomplete"));
          for(const t of r.items){
            assert(flat(ids.turns).includes(t.prompt));
            if(t.value)assert(text.includes(t.role==="story"?t.value:"“"+t.value+"”"));
          }
       });
       total++;
    });
 });
}
assert.equal(total,216);
console.log("Verified 108 visits in four panels, both versions, 20 filter combinations and all displayed replies");
"""


def test(page):
    body=page.read_bytes()
    assert hashlib.sha256(body).hexdigest()[:12]==page.stem.split("-")[-1]
    text=body.decode("utf8")
    assert text.count("<script>")==1 and "connect-src 'none'" in text
    assert all(k not in text for k in ("innerHTML","fetch(","http://","https://","src=","eval(","window.open"))
    js=text.split("<script>")[1].split("</script>")[0]
    assert "sha256-"+base64.b64encode(hashlib.sha256(js.encode()).digest()).decode() in text
    package=json.loads(base64.b64decode(re.search(r'atob\("([^"]+)"\)',js).group(1)))
    assert b.pin(package["panels"])==package["proof"]
    assert b.render(package)==text
    subprocess.run(["node","-e",JS],input=body,check=True,timeout=40)


if __name__=="__main__":
    path=Path(sys.argv[1])
    if path.is_dir(): path=b.make(path,int(sys.argv[2]))
    test(path)
