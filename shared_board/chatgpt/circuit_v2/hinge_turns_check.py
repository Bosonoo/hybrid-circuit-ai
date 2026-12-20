"""Exercise each reply and button without a browser, model or device."""
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess

TEST=r"""
const vm=require("vm"),body=require("fs").readFileSync(process.argv[2],"utf8");
const record=body.match(/id="records">([\s\S]*?)<\/script>/)[1];
const src=body.match(/<script>([\s\S]+?)<\/script>/)[1];
function ok(x){if(!x)throw Error("interruption viewer mismatch")}
class Tag{
 constructor(){this.children=[];this.value="";this.textContent=""}
 setAttribute(k,v){this[k]=v}
 append(...a){this.children.push(...a);if(!this.value&&a[0].value)this.value=a[0].value}
 replaceChildren(){this.children=[]}
}
const table={};for(const m of body.matchAll(/ id="([^"]+)"/g))table[m[1]]=new Tag();
table.records.textContent=record;
const db=JSON.parse(record),env=vm.createContext({document:{
   getElementById:k=>table[k],createElement:()=>new Tag()},Option:class{constructor(text,value){this.value=value}}});
vm.runInContext(src,env);
let n=0,yes=0;
for(const arm in db.arms)for(const i of db.seeds)for(const ph in db.phases)for(const k in db.sets){
 table.arm.value=arm;table.seed.value=String(i);table.phase.value=ph;table.task.value=k;table.task.onchange();
 const a=db.models[arm+i+ph][k];
 ok(a.sha===table.proof.textContent);
 table.lines.children[0].onclick();
 for(const [j,data] of a.runs.entries()){
   n++;yes+=data.marks.strict;
   ok(table.index.textContent==="History "+(j+1)+" of "+a.runs.length);
   ok(table.intro.children[0].textContent===db.sets[k][j].opening);
   ok(table.intro.children[1].textContent===(data.first[0]||"∅"));
   for (const b of ["apply","leave"]){
     ok(table[b].children.length===9);
     ok(table[b].children[0].textContent===db.sets[k][j][b]);
     for(let t=0;t<3;t++)ok(table[b].children[3*t+1].textContent===(data[b][t][0]||"∅"));
   }
   table.next.onclick()
 }
 table.prev.onclick();ok(table.lines.children.at(-1)["aria-current"]==="true");
 for(const button of ["miss","pass","misread"])if(!table[button].disabled){
   table[button].onclick();const idx=table.lines.children.findIndex(x=>x["aria-current"]==="true");ok(idx>=0);
   const row=a.runs[idx].marks;ok(button==="miss"?!row.strict:button==="pass"?row.strict:row.leave_opposite);
 }
}
console.log("verified",n,"paired histories",n*7,"answers",yes,"complete exchanges");
"""


def check(root,name):
    assert re.fullmatch("[a-z0-9_]+",name)
    p=root/"private_readings"/(name+".html")
    a,b=Path(__file__).with_name("hinge_turns.html").read_text(encoding="utf8").split("__PAYLOAD__")
    s=p.read_text(encoding="utf8")
    assert s.startswith(a) and s.endswith(b)
    middle=s[len(a):-len(b)]
    assert "<" not in middle and ">" not in middle and "&" not in middle
    assert json.loads(middle)["seeds"]
    subprocess.run([shutil.which("node"),"-",str(p)],input=TEST.encode(),check=True,timeout=120)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    check(**vars(cli.parse_args()))
