"use strict";
function demand(ok,why){ if(!ok)throw Error(why); }
function buildGraph(g) {
  const edges=g.edges,N=23,ALL=(1<<N)-1;
  const idx=Array.from({length:N},()=>Array(N).fill(-1)), available=Array(N).fill(0);
  edges.forEach(([r,c],e)=>{idx[r][c]=e; available[r]|=1<<c;});
  const pop=x=>{let a=0;while(x){x&=x-1;a++}return a;};
  const rows=Array.from({length:N},(_,i)=>i).sort((i,j)=>pop(available[i])-pop(available[j])||i-j);
  const memo=new Uint32Array(1<<N);
  function size(i,mask) {
    if(i==N)return 1;
    if(memo[mask])return memo[mask]-1;
    let w=0;
    for(let y=available[rows[i]]&mask; y; y&=y-1){
      const b=y&-y;
      w+=size(i+1,mask^b);
    }
    demand(w<4294967294,"count overflow");
    memo[mask]=w+1;
    return w;
  }
  demand(size(0,ALL)===g.count,"assignment count");
  function walk(index,forced) {
    let mask=ALL, rsrc=[], csrc=[], rank=0;
    if(!forced)demand(0<=index&&index<g.count&&Number.isInteger(index),"assignment range");
    for(let i=0;i<N;i++){
      const r=rows[i];
      for(let y=available[r]&mask; y; y&=y-1) {
        const b=y&-y,c=31-Math.clz32(b), total=size(i+1,mask^b);
        if(forced ? forced[r]===c : index<total){
          demand(total>0,"impossible assignment");
          mask^=b; rsrc[r]=csrc[c]=idx[r][c]; break;
        }
        rank+=total; if(!forced)index-=total;
      }
      demand(rsrc[r]>=0,"missing row");
    }
    demand(mask===0&&new Set(rsrc).size===23,"assignment");
    return {rsrc,csrc,rank};
  }
  function extend(...pins){
    const cols=Array(N).fill(-1), rs=new Set(); let taken=0;
    for(const i of pins){
      const [u,v]=edges[i]; if(rs.has(u)||cols[v]!==-1)return null;
      rs.add(u); cols[v]=u; taken|=1<<v;
    }
    let seen=0;
    function grow(r){
      for(let y=available[r]; y; y&=y-1) {
        const bit=y&-y;
        if(seen&bit)continue;
        seen|=bit;
        const c=31-Math.clz32(bit);
        if(cols[c]===-1||grow(cols[c])){cols[c]=r;return true;}
      }
      return false;
    }
    for(const r of rows)if(!rs.has(r)){seen=taken;if(!grow(r))return null;}
    const complete=[];
    cols.forEach((r,c)=>complete[r]=c);
    return walk(0,complete);
  }
  const cache=[];
  function local(goal){
    if(cache[goal])return cache[goal];
    const [i,j]=g.goals[goal],list=[];
    for(let a=0;a<23;a++)if(idx[i][a]>=0)for(let b=0;b<23;b++)if(idx[b][j]>=0){
      const e=idx[i][a],f=idx[b][j],x=extend(e,f);
      if(x!==null)list.push([e,f,x.rank]);
    }
    demand(list.length>0,"support");
    return cache[goal]=list;
  }
  return {g,walk,local,extend};
}
function link(graph,fit,decay,cut,reverse,strict) {
  const {g}=graph, ix=g.masks.indexOf(cut), suffix=decay?"":"0";
  const [left,right]=["left","right"].map(a=>fit.arms[a+suffix]);
  const rows=[left.letters[ix],right.letters[ix]];
  const key=(decay?"1":"0")+"/"+cut+(reverse?"_reverse":"")+"/"+(strict?"strict":"paired");
  const [fix,lo,hi,hist]=fit.expect[key];
  const set=new Set(hist.map(([x,y])=>x+":"+y));
  const val=(s,j)=>s.charCodeAt(j)-97;
  function rival(src,e,f,target) {
    const a=src.scores[e],b=src.scores[f];
    let id=-1,gap=-Infinity;
    for(let j=0;j<23;j++)if(j!==target){
      const m=Math.min(a[j]-a[target],b[j]-b[target]);
      if(m>gap){gap=m;id=j}
    }
    return {id,gap,values:[[a[target],a[id]],[b[target],b[id]]]};
  }
  function judge(t,e,f){
    const x=t.length===5?t[3]:t[2],y=t.length===5?t[4]:t[2];
    const pos=reverse?115*f+e:115*e+f;
    const a=val(rows[0],pos),b=val(rows[1],pos);
    const le=val(left.direct,300+e),lf=val(left.direct,300+f);
    const re=val(right.direct,300+e),rf=val(right.direct,300+f);
    const copy=le===x||lf===x||re===y||rf===y,raw=(a===x&&b===y);
    const evidence=left.scores?[rival(left,e,f,x),rival(right,e,f,y)]:null;
    const impossible=evidence!==null&&evidence.every(v=>v.gap>=0);
    return {t,e,f,x,y,a,b,le,lf,re,rf,raw,copy,hit:raw&&(!strict||!copy),evidence,impossible};
  }
  const always=Array.from(fix,ch=>ch==="1"), options=[];
  g.goals.forEach((t,i)=>{
    const s=graph.local(i).map(([e,f,rank])=>({...judge(t,e,f),rank}));
    demand(s.every(u=>u.hit)===always[i],"inconsistent fixed test");
    options.push(s);
  });
  function read(index){
    const m=graph.walk(index);
    demand(m.rank===index,"unrank");
    const act=t=>judge(t,m.rsrc[t[0]],m.csrc[t[1]]);
    const cells=g.goals.map(act),test=g.reserved.map(act);
    const total=cells.filter(u=>u.hit).length, transfer=test.filter(u=>u.hit).length;
    const done=g.blocks.map(p=>p.every(j=>cells[j].hit));
    demand(set.has(total+":"+transfer)&&total>=lo&&total<=hi,"unrecorded score");
    return {m,cells,test,total,transfer,done};
  }
  function exhibit(){
    if(!left.scores)return null;
    for(const [block,ids] of g.blocks.entries()){
      const x=ids[0],y=ids.find(k=>g.goals[k][0]!==g.goals[x][0]&&g.goals[k][1]!==g.goals[x][1]);
      demand(y!==undefined,"incomplete rectangle");
      for(const a of options[x]) if(a.raw&&a.impossible) for(const b of options[y]) if(b.raw&&b.impossible){
        const m=graph.extend(a.e,a.f,b.e,b.f); if(!m)continue;
        const v=read(m.rank);
        if(ids.every(j=>v.cells[j].raw&&v.cells[j].impossible))return {rank:m.rank,choice:x,block};
      }
    }
    return null;
  }
  return {always,options,lo,hi,hist,read,exhibit};
}
function conflict(data,record){
  const [code,mode,num,r1,r2,b1,b2,e,f,h,i,j,k,l,m,axis]=record;
  const fit=data.fits[code],g=data.graphs[code[0]],ids=g.blocks[num-1];
  demand((mode==="paired"||mode==="strict")&&(axis==="r"||axis==="c"),"header");
  const view=link(buildGraph(g),fit,1,"physical",false,mode==="strict");
  const pick=(rank,flags,y0,y1,x0,x1)=>{
    const q=view.read(rank-1);
    const cells=ids.map(t=>q.cells[t]);
    demand(!q.done[num-1]&&cells.map(c=>+c.hit).join("")===flags,"incomplete");
    demand(cells.every((c,p)=>c.e===[y0,y1][p>>1]&&c.f===[x0,x1][p%2]),"local donors");
    demand(cells[0].x===cells[3].x&&cells[1].x===cells[2].x&&cells[0].x!==cells[1].x,"pattern");
    demand(cells.every(c=>c.x===cells[0].y||c.x===cells[0].x)&&cells.every(c=>c.y!==c.x),"reversal");
    return {rank,cells};
  };
  const a=pick(r1,b1,e,f,h,i),b=pick(r2,b2,j,k,l,m);
  const row=axis==="r",paths=row?[[0,1],[2,3]]:[[0,2],[1,3]];
  demand(r1!==r2,"distinct assignments");
  demand(row?(h===l&&i===m&&e!==j&&f!==k):(e===j&&f===k&&h!==l&&i!==m),"endpoints");
  const parts=[a,b].map(p=>{
    const index=paths.findIndex(t=>t.every(s=>p.cells[s].hit));
    demand(index>=0,"path");
    return {...p,index,path:paths[index]};
  });
  demand(parts[0].index!==parts[1].index,"opposed");
  return {parts,g,ids,code,mode,num,row,axes:row?["row","column"]:["column","row"],
          donors:row?[h,i]:[e,f],marks:[a.cells[0].x,a.cells[0].y]};
}
