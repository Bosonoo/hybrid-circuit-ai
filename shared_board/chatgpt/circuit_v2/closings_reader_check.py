"""Replay all private reader choices offline. Only the checked source is executed."""
from pathlib import Path
import sys
import argparse
import json
import shutil
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parent))
from closings_reader import TOKEN,destination,build

CASES=r"""
const fs=require("fs"),vm=require("vm");
function check(test){if(!test)throw Error("reader mismatch")}
let raw=fs.readFileSync(process.argv[2],"utf8").replaceAll("\r\n","\n");
let template=fs.readFileSync(process.argv[3],"utf8").replaceAll("\r\n","\n");
const [before,after]=template.split("/*LOCAL*/{}");
check(raw.startsWith(before)&&raw.endsWith(after));
let text=raw.slice(before.length,raw.length-after.length);
check(!/[<>&]/.test(text));
const data=JSON.parse(text);
class Tag {
 constructor(s="",tag="text"){
  this.tag=tag;this.value="";this.textContent=s;this.className="";
  this.classList={remove(){},add(){}};this.children=[];this.disabled=false;
 }
 append(...a){this.children.push(...a)}
 replaceChildren(...a){this.children=a;this.textContent="";this.value=a.length?a[0].value:""}
 setAttribute(n,v){this[n]=v}
 scrollIntoView(){this.called=true}
 read(){return this.textContent+this.children.map(y=>y.read()).join("")}
}
const nodes={};
for(let r of template.matchAll(/ id="([a-z]+)"/g)){check(!nodes[r[1]]);nodes[r[1]]=new Tag()}
const ctx=vm.createContext({input:data,document:{getElementById:k=>nodes[k],createTextNode:v=>new Tag(v),
 createElement:s=>new Tag("",s)}});
const code=template.match(/<script>([\s\S]+?)<\/script>/)[1].replace("/*LOCAL*/{}","input");
vm.runInContext(code,ctx,{timeout:20000});
function select(k,v){
 let n=nodes[k];check(n.children.some(c=>c.value===String(v)));
 n.value=String(v);n.onchange()
}
let drafts=0,replies=0,jumps=0,mentions=0,comparisons=0;
const tagNames=["name","obj","job","twin","alt"];
for(let g of data.groups){
 select("model",g.arm);select("seed",g.seed);select("phase",g.phase);select("probe",g.mode);
 check(nodes.receipt.textContent===g.receipt);
 for(let y of g.samples){
  const q=data.cases[y.index];
  select("request",y.index);
  check(nodes.question.textContent===q.long&&nodes.proof.textContent===y.proof);
  check(nodes.draft.read()===(y.text||"Empty response"));
  check(!nodes.jump.disabled===(y.words>900));
  if(!nodes.jump.disabled){nodes.jump.onclick();check(nodes.position.textContent.includes("901"));jumps++}
  let textNodes=nodes.draft.children.filter(k=>k.tag==="mark");
  check(textNodes.length===y.contacts.length);
  for(let t=0;t<textNodes.length;t++){
   const [a,b,i,c]=y.contacts[t];
   let w=textNodes[t].read();
   check(w===y.text.slice(a,b));
   check(w.toLowerCase().replace(/'s$/,"")===q[tagNames[c]].toLowerCase());
   check(i<=y.words&&i>0);mentions++;
  }
  for(let k of nodes.terms.children){
   const word=k.children[0].textContent;
   const matches=y.contacts.filter(l=>q[tagNames[l[3]]]===word);
   check(k.disabled===(matches.length===0));
   if(matches.length)for(let z of [...matches,matches[0]]){
    k.onclick();check(nodes.position.textContent===word+" · word "+z[2]+" of "+y.words);
   }
  }
  let parts=nodes.answers.children.flatMap(g=>g.children.slice(1));
  check(parts.length===8);
  parts.forEach((p,k)=>{
   const a=y.answers[k];check(p.children[0].read()===a.q);
   const x=p.children[1].children;
   check(x[0].read()===(a.actual||"Empty response"));
   check(a.score?x[1].read()==="Correct":x[1].read().endsWith(a.expected));
   replies++;
  });
  nodes.twin.onclick();
  check(nodes.proof.textContent===g.samples[y.index^1].proof);
  nodes.twin.onclick();check(nodes.proof.textContent===y.proof);
  if(!nodes.compare.disabled){
   nodes.compare.onclick();check(nodes.phase.value!==g.phase&&nodes.probe.value===g.mode);
   check(nodes.question.textContent===q.long);
   select("phase",g.phase);check(nodes.proof.textContent===y.proof);comparisons++;
  }
  drafts++;
 }
}
check(drafts===data.groups.length*12&&replies===drafts*8);
console.log("CLOSINGS checked",drafts,"drafts",replies,"answers",mentions,"mentions",jumps,"late jumps",comparisons,"comparisons")
"""


def verify(root,name):
    build(root,name,True)
    fn=destination(root,name)
    source=Path(__file__).with_name("closings_reader.html")
    assert source.read_text(encoding="utf8").count(TOKEN)==1
    if not shutil.which("node"):
        raise RuntimeError("Node required for offline checks")
    result=subprocess.run([shutil.which("node"),"-",str(fn),str(source)],input=CASES.encode(),
                            stderr=subprocess.PIPE,timeout=300)
    if result.returncode:
        print("Offline verification failed. No draft content shown.")
        raise SystemExit(result.returncode)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    verify(**vars(cli.parse_args()))
