const fs=require("fs"), vm=require("vm");
const data=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
vm.runInThisContext(fs.readFileSync("explore_core.js","utf8"));
let forms=0,total=0,support=0;console.time("all");
for(const [t,g] of Object.entries(data.graphs)){
 const b=buildGraph(g);
 for(let i=1;i<=3;i++){
  const fit=data.fits[t+i];let states=0;
  for(const m of g.masks)for(const d of [true,false])for(const r of [true,false])for(const s of [true,false]){
    const c=link(b,fit,d,m,r,s);forms++;
    for(const k of [0,1,g.count-1,31415,Math.floor(g.count/2)]){c.read(k);total++}
    if(i==1&&d&&!r&&!s&&m==="physical"){
     c.options.forEach((a,j)=>a.forEach(({e,f,rank,hit})=>{
        const z=c.read(rank).cells[j];demand(z.e===e&&z.f===f&&z.hit===hit,"edge");support++;
     }));
    }
    if(!s&&fit.extreme){
      const key=Number(d)+"/"+m+(r?"_reverse":"");
      const a=fit.extreme[key][0],opt=c.exhibit();
      demand(!!a===!!opt,"eligible");
      if(opt){const x=c.read(opt.rank);demand(g.blocks[opt.block].every(i=>x.cells[i].impossible&&x.cells[i].raw&&!x.cells[i].copy),"proof");}
    }
    states++;
  }
  demand(states==Object.keys(fit.expect).length,"configs")
 }
 console.log(t,g.count,forms,total,support)
}
console.timeEnd("all")
let tally={};
for (const t of data.duels||[]){
 const c=conflict(data,t),k=c.row?"rows":"cols";
 tally[k]=1+(tally[k]||0);
}
console.log("Verified all short conflicts",tally);
