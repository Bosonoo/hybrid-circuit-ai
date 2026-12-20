"""Verify offline viewer final pixels and play/step controls in Node, without a browser."""
import argparse
from pathlib import Path
import subprocess
import shutil
import re

CHECK=r"""
const fs=require("fs"),z=require("zlib"),crypto=require("crypto"),vm=require("vm");
const page=fs.readFileSync(process.argv[2],"utf-8");
const raw=page.match(/id="records">([\s\S]+?)<\/script>/)[1],source=page.match(/<script>([\s\S]+?)<\/script>/)[1];
function check(c){if(!c)throw Error('mismatch');}
const loaded=new Map();
class Img{set src(x){if(!loaded.has(x)){
 const bytes=Buffer.from(x.split(',')[1],"base64");
 const all=z.inflateSync(bytes.subarray(41,bytes.length-16));check(all.length===450*2401);
 const v=Buffer.alloc(4*450*800);
 for(let y=0;y<450;y++){check(all[y*2401]===0);for(let p=0;p<800;p++){
  const a=4*(y*800+p),b=y*2401+1+3*p;
  v[a]=all[b];v[a+1]=all[b+1];v[a+2]=all[b+2];v[a+3]=255;
 }}
 if(loaded.size>5)loaded.clear();loaded.set(x,v);
}this.data=loaded.get(x);this.onload();}}
let screen=null,queued=null;
const ctx={drawImage(x){screen=x.data},getImageData(){return {data:Buffer.from(screen)}},putImageData(x){screen=x.data},fillRect(){},clearRect(){}};
class Element{constructor(){this.arr=[];} getContext(){return ctx;}append(x){if(!this.arr.length)this.value=x.value;this.arr.push(x);} replaceChildren(){this.arr=[];}}
const dom={records:{textContent:raw},rate:{value:'250'}};
const env={performance:{now:()=>102},document:{getElementById:k=>dom[k]??=new Element(),createElement:()=>new Element()},Image:Img,requestAnimationFrame:cb=>{queued=cb;},atob:x=>Buffer.from(x,"base64").toString('latin1'),Uint8Array,Uint16Array,DataView,console};
vm.createContext(env);
vm.runInContext(source,env);
let total=0,errors=0,count=0;
const pixels=Buffer.alloc(800*450*3);
for(let name of dom.model.arr.map(x=>x.value)){
 dom.model.value=name;dom.model.onchange();
 for(let q of dom.question.arr){
    dom.question.value=q.value;dom.question.onchange();
    const a=vm.runInContext("current",env);count++;total+=a.ticks;errors+=!a.pass2;
    if(q.value===0){
      dom.first.onclick();dom.step.onclick();check(dom.timeline.value===1);
      dom.run.onclick();queued(500);check(dom.timeline.value===100);dom.run.onclick();
      dom.timeline.value=3;dom.timeline.oninput();check(dom.timeline.value===3);dom.end.onclick();
    }
    check(a.ticks===dom.timeline.value);
    for(let j=0,p=0;j<screen.length;j+=4){pixels[p++]=screen[j];pixels[p++]=screen[j+1];pixels[p++]=screen[j+2];}
    check(crypto.createHash("sha256").update(pixels).digest("hex")===a.sha);
 }
 if(!dom.bad.disabled){dom.bad.onclick();check(dom.grade.textContent==="Miss");}
}
console.log('Checked offline replay',count,total,errors);
"""


def verify(root,name):
    assert re.fullmatch("[a-z0-9_]+",name)
    node=shutil.which("node")
    if not node:
        raise RuntimeError("Node is required for this optional check.")
    page=root/"private_readings"/(name+".html")
    # The checker runs only our own template. The embedded data stays inert.
    template=Path(__file__).with_name("frieze_view.html").read_text(encoding="utf8")
    a,b=template.split("__PAYLOAD__")
    source=page.read_text(encoding="utf8")
    assert source.startswith(a) and source.endswith(b)
    raw=source[len(a):-len(b)]
    assert "<" not in raw and ">" not in raw
    import json
    json.loads(raw)
    subprocess.run([node,"-",str(page)],input=CHECK.encode(),check=True,timeout=240)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("name")
    v=p.parse_args()
    verify(v.root,v.name)
