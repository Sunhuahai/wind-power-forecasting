const ids=Object.keys(samples).filter(k=>k!=='cluster'), cap=t=>t==='cluster'?52.16:['F08','F12'].includes(t)?5:5.27
const decode=s=>new Uint8Array(Uint8Array.fromBase64?Uint8Array.fromBase64(s):Uint8Array.from(atob(s),c=>c.charCodeAt(0))).buffer
const inputs={},trees=new WeakMap()
const scriptPromises={}
function loadScript(src){
 if(!scriptPromises[src])scriptPromises[src]=new Promise((resolve,reject)=>{
  const el=document.createElement('script')
  el.src=src;el.async=false
  el.onload=()=>resolve(src)
  el.onerror=()=>{delete scriptPromises[src];el.remove();reject(Error('无法加载界面资源 '+src))}
  document.head.appendChild(el)
 })
 return scriptPromises[src]
}
async function ensureScripts(names){
 for(const name of names)await loadScript(name)
}
let ultraInputsPromise=null
function ensureUltraInputs(){
 if(!ultraInputsPromise)ultraInputsPromise=(async()=>{
  await Promise.all(Object.keys(samples).map(async key=>{
   if(inputs[key])return
   const legacy=samples[key].x
   if(typeof legacy==='string'){inputs[key]=new Float32Array(decode(legacy));return}
   const res=await fetch('data/ultra-x/'+encodeURIComponent(key)+'.f32')
   if(!res.ok)throw Error('无法加载超短期输入特征 '+key)
   const buf=await res.arrayBuffer()
   inputs[key]=new Float32Array(buf)
  }))
 })().catch(err=>{ultraInputsPromise=null;throw err})
 return ultraInputsPromise
}
async function ensureDayData(){await loadScript('day-data.js')}
async function ensureDayAssets(){await loadScript('day-model.js');await ensureDayData()}
function featureInput(t){
 const cached=inputs[t]
 if(cached)return cached
 const legacy=samples[t]?.x
 if(typeof legacy==='string'){
  const decoded=new Float32Array(decode(legacy));inputs[t]=decoded;return decoded
 }
 throw Error('超短期输入特征尚未加载')
}
function currentPack(){
 if(typeof active==='undefined')return boost
 return active[u]||(u?boost:forest)
}
function predict(t,i,pack=currentPack(),input){
 if(!pack||!pack[t])throw Error('当前模型版本尚未加载')
 const x=input??(()=>{const s=samples[t], data=featureInput(t),width=data.length/s.times.length
 return data.subarray(i*width,(i+1)*width)})()
 return pack[t].map(m=>{
  let buf=trees.get(m)
  if(!buf){buf=new DataView(decode(m[1]));trees.set(m,buf)}
  let y=Math.fround(m[0])
  for(let off=0;off<buf.byteLength;){
   let size=buf.getUint16(off,true);off+=2
   let a=off
   for(;;){
    const l=buf.getInt16(a,true),k=buf.getInt16(a+2,true),v=buf.getFloat32(a+4,true)
    if(l<0){y=Math.fround(y+v);break}
    const u=x[k<0?~k:k]
    a=off+8*(l+((Number.isNaN(u)?k<0:u<v)?0:1))
   }
   off+=8*size
  }
  return Math.max(0,Math.min(t==='cluster'?51270:cap(t)*1000,y))/1000
 })
}
function ahead(t,d,pack=currentPack(),input){
 if(!pack||!pack[t])throw Error('当前模型版本尚未加载')
 if(!input&&typeof days==='undefined')throw Error('日前数据尚未加载')
 return (input??days[d].x).map(x=>pack[t].reduce((sum,node)=>{
  while(Array.isArray(node))node=node[Math.fround(x[node[0]])<=node[1]?2:3]
  return sum+node
 },0)/pack[t].length)
}
function total(list){return list[0].map((_,i)=>list.every(row=>Number.isFinite(row[i]))?list.reduce((v,row)=>v+row[i],0):null)}
function stats(p,a){
 const e=p.flatMap((v,i)=>Number.isFinite(a[i])&&Number.isFinite(v)?[v-a[i]]:[])
 return {n:e.length,mae:e.length?e.reduce((s,x)=>s+Math.abs(x),0)/e.length:null,rmse:e.length?Math.sqrt(e.reduce((s,x)=>s+x*x,0)/e.length):null}
}
function validate(pack,ultra){
 const targets=ultra?[...ids,'cluster']:ids
 if(!pack||Object.keys(pack).length!==targets.length)throw Error('对象数量不匹配')
 for(const t of targets){
  const set=pack[t]
  if(!Array.isArray(set)||!set.length||set.length>256||ultra&&set.length!==16)throw Error(t+' 模型数量错误')
  function check(n,depth){
   if(Number.isFinite(n)&&n>=0&&n<=cap(t))return
   if(depth>20||!Array.isArray(n)||n.length!==4||!Number.isInteger(n[0])||n[0]<0||n[0]>=10||!Number.isFinite(n[1]))throw Error(t+' 节点非法')
   check(n[2],depth+1);check(n[3],depth+1)
  }
  for(const m of set){
   if(!ultra){check(m,0);continue}
   if(!Array.isArray(m)||m.length!==2||!Number.isFinite(m[0])||Math.abs(m[0])>1e6||typeof m[1]!=='string'||!m[1])throw Error('基值或编码错误')
   const b=new DataView(decode(m[1]))
   for(let o=0;o<b.byteLength;){
    const count=b.getUint16(o,true);o+=2
    if(!count)throw Error('空树')
    for(let i=0;i<count;i++,o+=8){
     const l=b.getInt16(o,true),k=b.getInt16(o+2,true),v=b.getFloat32(o+4,true)
     if(!Number.isFinite(v)||Math.abs(v)>1e20||l!==-1&&(l<=i||l+1>=count||(k<0?~k:k)>=(t==='cluster'?202:298)))throw Error('节点或特征越界')
    }
   }
  }
 }
 return pack
}
