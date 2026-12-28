"""Exercise paths through every pair in the local CARTPATH reader, without a network."""
from pathlib import Path
import sys,hashlib,json,re,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cartpath_view as book

PRE="""
class Element {
 constructor(){this.options=[];this.value='';this.textContent='';this.children=[];this.checked=false}
 append(a){this.children.push(a)}
 replaceChildren(...nodes){this.children=nodes;this.options=nodes;this.value=nodes.length?nodes[0].value:""}
 get selectedIndex(){return this.options.findIndex(x=>x.value===this.value)}
 set selectedIndex(k){this.value=this.options[k].value}
}
class Option {constructor(label,value){this.label=label;this.value=value}}
const nodes=Object.fromEntries(IDS.map(v=>[v,new Element()]));
const document={getElementById:v=>nodes[v],createElement:k=>new Element()};
nodes.marks.checked=true;nodes.mode.value="free";
"""
TEST="""
for(const [k,examples]of Object.entries(D)){
 el('seed').value=k;el('seed').onchange();el("choice").value="0";
 if(examples.length!==48)throw Error("missing");
 el('prev').onclick();if(el('choice').value!=="47")throw Error("wrap");
 el('next').onclick();if(el('choice').value!=="0")throw Error("next");
 for(const [i,v]of examples.entries()){
  el('choice').value=String(i);el('choice').onchange();
  if(v.text!==el('question').textContent||el('goal').textContent!==v.goal)throw Error("prompt");
  const grid=el("grid");
  for(const [n,c]of grid.children.entries()){
    const p=v.stories[n];
    if(c.children[1].textContent!==(p.text||"[No text]"))throw Error("story");
    if(c.children[3].textContent.includes("All five")!==!!p.pass)throw Error("pass");
    if(c.children[3].textContent.includes("Visit passed")!==!!p.delivered)throw Error("delivery");
    if(c.children[2].children.length!==5)throw Error("missing");
  }
  for(const [name,change]of [["flip",2],["mate",3],["change",1]]){
   el(name).onclick();
   if(Number(el("choice").value)!==(i^change))throw Error("swap");
   el(name).onclick();
  }
  el("marks").checked=false;el("marks").onchange();
  if(el("goal").textContent||grid.children.some(c=>c.children.length!==2))throw Error("hidden");
  for(const m of ["start","close","new"]){
   el("mode").value=m;el("mode").onchange();
   if(grid.children.some(c=>c.children.length!==4))throw Error("draft visible marks");
   el("marks").checked=true;el("marks").onchange();
   if(grid.children.length!==2)throw Error("copies");
   for(const [n,c]of grid.children.entries()){
     const b=v.drafts[m][n];
     if(c.children[1].textContent!==b.prefix||c.children[3].textContent!==(b.text||"[No text]"))throw Error("wrong draft");
     if(c.children[4].textContent.includes("Completed")!==!!b.ok)throw Error("incorrect assistance");
     if(!c.children[5].textContent.endsWith(b.ref))throw Error("reference missing");
   }
   el("marks").checked=false;el("marks").onchange();
  }
  el("mode").value="free";
  el("marks").checked=true;el("marks").onchange();
 }
 if(examples.some(t=>t.conflict)){
  el("example").onclick();
  if(!examples[Number(el("choice").value)].conflict)throw Error("not a mismatch");
 }
 console.log("CARTPATH",k,"96 free stories and 288 discarded branches verified, including swaps and score visibility");
}
"""


def test(h,name):
    m=re.fullmatch(r"endings-(1|12|123)-([0-9a-f]{12})\.html",name)
    assert m
    root,data=book.material(h,tuple(map(int,m[1])))
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c").replace("&","\\u0026")
    path=root/name
    assert path.resolve()==path
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:12]==m[2]
    doc=book.PAGE.replace("__DATA__",payload)
    assert doc.encode()==raw
    html,script=doc.split("<script>")
    body,end=script.split("</script>")
    assert "http"not in body.lower()and "innerHTML"not in body and end=="</body></html>"
    ids=re.findall(' id="([a-z0-9]+)"',html)
    assert len(ids)==len(set(ids))and 'type="checkbox" checked' in html
    subprocess.run(["node","-"],input=(PRE.replace("IDS",json.dumps(ids))+body+TEST).encode(),check=True,timeout=60)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]),sys.argv[2])
