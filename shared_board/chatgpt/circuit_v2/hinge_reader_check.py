"""Read the local, escaped HINGE payload as data. Verify each interactive view."""
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess

TEST=r"""
const vm=require("vm"),body=require("fs").readFileSync(process.argv[2],"utf8").replaceAll("\r\n","\n");
const src=body.match(/<script>([\s\S]+?)<\/script>/)[1];
function ok(x){if(!x)throw Error("draft or control mismatch")}
class Tag{
 constructor(t=""){this.value="";this.children=[];this.className="";this.classList={toggle:()=>{}};
  this.textContent=t;this.style={};this.scrollHeight=30;this.scrollTop=0}
 append(...a){this.children.push(...a)}
 replaceChildren(...a){this.textContent="";this.children=a;this.value=a.length?a[0].value:""}
 setAttribute(k,v){this[k]=v}
 getBoundingClientRect(){return {top:40}}
}
const table={};for(const m of body.matchAll(/ id="([^"]+)"/g))table[m[1]]=new Tag();
const raw=JSON.parse(src.slice(src.indexOf("const db=")+9,src.indexOf(";\nconst el=")));
const env=vm.createContext({archive:raw,document:{getElementById:k=>table[k],createElement:()=>new Tag(),
    createTextNode:t=>new Tag(t),createDocumentFragment:()=>new Tag()},
    Option:class{constructor(t,v){this.value=String(v)}}});
vm.runInContext(src.slice(0,src.indexOf("const db="))+"const db=archive"+src.slice(src.indexOf(";\nconst el=")),env);
const asText=x=>x.textContent+x.children.map(asText).join("");
let count=0,replies=0,terms=0,spans=0,passed=0;
for(const r of raw.rows){
 for(const key of ["arm","seed","kind","phase"])table[key].value=String(r[key]);
 table.case.value=String(r.j);table.case.onchange();count++;
 ok(r.ask===table.prompt.textContent&&table.sha.textContent===r.a.proof);
 ok(table.timeline.children.length===4&&table.bar.children.length===12);
 ok(table.total.textContent===(r.ok?"All checks passed":"Visit incomplete"));
 ok(table.outside.hidden===!r.controls.length);
 passed+=+r.ok;
 for(const mode of ["terms","shared","plain"]){
    table[mode].onclick();
    ok(asText(table.draft)===r.s);
    const parts=table.draft.children[0].children;
    const marked=parts.filter(x=>!!x.className);
    if(mode==="shared"){
       ok(marked.length===r.span.all8);
       ok(marked.filter(x=>x.className==="future").length===(r.phase==="original"?r.marks.split("1").length-1:0));
       spans+=marked.length;
    }else if(mode==="plain")ok(!marked.length);else {
       const t=(r.s.toLowerCase().match(/[a-z]+(?:'[a-z]+)?/g)||[]);
       ok(t.filter(w=>[r.name.toLowerCase(),r.obj,r.job,r.alt].includes(w)).length===marked.length);
       terms+=marked.length
    }
 }
 for(const key of ["revised","idea","outside"]){
   if(key==="outside"&&!r.controls.length)continue;
   table[key].onclick();
   const expected=key==="outside"?r.controls:[...r.qa.slice(0,2),...(key==="idea"?r.qa.slice(5):r.qa.slice(2,5))];
   ok(table.questions.children.length===expected.length);
   for(const [i,[q,a,t,yes,stop]] of expected.entries()){
      const row=table.questions.children[i].children;
      ok(row[0].textContent===q&&row[1].textContent===(a||"∅"));
      ok(row[2].textContent===(yes?"✓ Correct":"× Expected "+t)+(stop==="end"?"":" · reached cap"));
   }
 }
 replies+=r.qa.length+r.controls.length;
 if(r.j===0){
    const a=table.sha.textContent;
    for(const key of ["other","short","swap"]){
      table[key].onclick();
      if(key==="other")ok(table.case.value==="1");
      if(key==="short")ok(table.kind.value!==r.kind);
      if(key==="swap")ok(table.phase.value!==r.phase);
      for(let i=1;i<(key==="swap"?raw.phases.length:2);i++)table[key].onclick();
      ok(a===table.sha.textContent);
    }
 }
}
ok(count===raw.seeds.length*576&&replies===count*10);
console.log("verified",count,"drafts",replies,"answers",terms,"terms",spans,"shared words",passed,"accepted");
"""


def check(root,name):
    assert re.fullmatch("[a-zA-Z0-9_]+",name)
    p=root/"private_readings"/(name+".html")
    a,b=Path(__file__).with_name("hinge_reader.html").read_text(encoding="utf8").split("/*DATA*/{}")
    s=p.read_text(encoding="utf8")
    assert s.startswith(a) and s.endswith(b)
    middle=s[len(a):-len(b)]
    assert "<" not in middle and ">" not in middle and "&" not in middle
    assert json.loads(middle)["seeds"]
    subprocess.run([shutil.which("node"),"-",str(p)],input=TEST.encode(),check=True,timeout=300,stderr=subprocess.PIPE)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    check(**vars(cli.parse_args()))
