const $ = id => document.getElementById(id)
const names = ['IFS 12Z','AIFS 12Z','AIFS 18Z','GFS 18Z','GEFS 18Z','IFS ENS 00Z','AIFS ENS 12Z']
const colors = ['#087f87','#7486b1','#7054d7','#e18a29','#b33a6a','#1884cf','#6d9138']
const pad = n => String(n).padStart(2,'0')
const local = iso => iso ? iso.slice(5,16).replace('T',' ') : '—'
const clock = () => new Date(Date.now()+28800000).toISOString()
const hour = n => pad((n+24)%24)+':00'
let data, past=false, series=[], selected=new Set([0,2,3]), day='', mode='compare'
let x, y, width, height
function updateTime(){
  $('clock').innerHTML='北京时间 <b>'+clock().slice(11,19)+'</b>'
}
updateTime()
setInterval(updateTime,1000)
function stat(label,value,suffix=''){
  return '<div class="stat"><span>'+label+'</span><b>'+value+'</b><small>'+suffix+'</small></div>'
}
function render(){
  if(!data)return
  const {target,checked,sources,history}=data
  const days=Object.keys(history)
  const count=sources.filter(s=>s.points.length===s.expected).length
  const total=sources.reduce((v,s)=>v+s.expected,0)
  const ready=sources.reduce((v,s)=>v+s.points.length,0)
  const latest=sources.map(s=>s.received).filter(Boolean).sort().at(-1)
  const current=target>clock().slice(0,10)
  $('live').className=past?'':'on'
  $('past').className=past?'on':''
  $('badge').className='badge'+(!past&&(!current||count<7)?' warn':'')
  $('badge').textContent=past?'历史回放 · 验证集':!current?'快照已过期 · 等待更新':count===7?'日前气象 · 已到齐':'日前气象 · 等待补齐'
  $('title').textContent=past?'十机功率预测回放':target.slice(5,7)+' 月 '+target.slice(-2)+' 日风速预报'
  $('desc').textContent=past?days[0]+' 至 '+days.at(-1)+' · 共同完整日':target+' · 广西十机风场'
  $('foot').textContent=past?'研究代理结果 · 未接入实时场站功率':'每日自动采集与复核  05:00 · 07:30 · 08:15 · 08:30'
  $('list').replaceChildren()
  if(past){
    if(!history[day]) day=days.at(-1)
    const r=history[day]
    $('stats').innerHTML=stat('完整日',days.length,'天')+stat('V38 日准确率',r.scores[0],'%')+stat('V6 日准确率',r.scores[1],'%')
    $('choice').innerHTML=days.reverse().map(d=>'<option>'+d+'</option>').join('')
    $('choice').value=day
    $('heading').textContent='预测与实测 · MW'
    $('sub').textContent='十机总功率 · 小时均值'
    series=['实测','V38','V6'].map((label,i)=>({label,color:['#193951','#00a38e','#d89136'][i],
      points:r[['actual','V38','V6'][i]].map((v,h)=>[h,v])}))
    $('side').textContent='日前模型对比'
    $('sideNote').textContent=day+' · 单日误差'
    for(const key of ['V38','V6']){
      const errors=r[key].map((v,i)=>v-r.actual[i])
      const mean=arr=>arr.reduce((a,b)=>a+b)/arr.length
      $('list').innerHTML+='<div class="source"><strong>'+key+'</strong><strong>'+ (key==='V38'?'多源融合':'IFS ENS 基线')+'</strong><small>小时 MAE</small><b>'+mean(errors.map(Math.abs)).toFixed(2)+' MW</b><small>小时 RMSE</small><b>'+Math.sqrt(mean(errors.map(e=>e*e))).toFixed(2)+' MW</b></div>'
    }
    $('list').innerHTML+='<p class="note">上方准确率来自原生 10 分钟广西研究代理评分。图表及右侧误差基于小时均值，不能用于正式考核。</p>'
    $('note').textContent='V38 结合多源气象、上风向特征和 TimeXer。选择日期，可查看不同风况下两套模型的误差。'
  }else{
    $('stats').innerHTML=stat('气象批次',count,'/ 7')+stat('有效时次',ready,'/ '+total)+stat('最近到达',latest?latest.slice(11,16):'—')
    $('heading').textContent='100 米风速 · m/s'
    $('sub').textContent='目标日 00:00 – 23:00 · 点击图例切换预报源'
    $('choice').innerHTML='<option value="compare">三源对比</option><option value="all">全部来源</option><option value="custom">自选来源</option>'
    $('choice').value=mode
    series=sources.map((s,i)=>({label:names[i],color:colors[i],points:s.points,step:i===3?1:i===0||i===4||i===5?3:6}))
    $('side').textContent='气象到达记录'
    $('sideNote').textContent='最近检查 '+local(checked)+' · Z 表示世界时'
    sources.forEach((s,i)=>{
      const ok=s.points.length===s.expected
      $('list').innerHTML+='<div class="source"><strong>'+names[i]+'</strong><span class="status '+(ok?'':'warn')+'">'+s.points.length+' / '+s.expected+'</span><small>起报 '+local(s.issued)+'</small><small>到达 '+local(s.received)+'</small></div>'
    })
    $('note').textContent='数据来自 ECMWF 与 NOAA。圆点为原始预报，连线为线性插值，缺失时次留空。IFS ENS 使用集合平均风速，GEFS 与 AIFS ENS 使用控制成员，其余展示中心格点。到达记录包含跨日边界时次。'
  }
  $('legend').innerHTML=series.map((s,i)=>'<button class="key '+(selected.has(i)?'':'off')+'" aria-pressed="'+selected.has(i)+'" style="--c:'+s.color+'"><i></i>'+s.label+'</button>').join('')
  Array.from($('legend').children).forEach((button,i)=>button.onclick=()=>{
    if(selected.has(i)&&selected.size===1)return
    if(selected.has(i))selected.delete(i);else selected.add(i)
    if(!past)mode='custom'
    render()
  })
  draw()
}
function value(s,h){
  const before=s.points.filter(p=>p[0]<=h).at(-1), after=s.points.find(p=>p[0]>=h)
  if(!before||!after)return null
  if(before===after)return before[1]
  if(after[0]-before[0]>s.step)return null
  return before[1]+(after[1]-before[1])*(h-before[0])/(after[0]-before[0])
}
function draw(){
  const svg=$('chart')
  $('tip').hidden=true
  width=svg.clientWidth; height=svg.clientHeight
  const shown=series.filter((s,i)=>selected.has(i))
  const peak=Math.max(1,...shown.flatMap(s=>s.points.map(p=>p[1])))
  const floor=Math.min(0,...shown.flatMap(s=>s.points.map(p=>p[1])))
  const step=Math.ceil((peak-floor)/5)
  const low=Math.floor(floor/step)*step, high=Math.ceil(peak/step)*step
  x=h=>35+h*(width-55)/23
  y=v=>12+(high-v)*(height-44)/(high-low)
  let html='<defs><clipPath id="bounds"><rect x="31" width="'+(width-46)+'" height="'+height+'"/></clipPath></defs>'
  for(let v=low;v<=high;v+=step){
    html+='<path d="M35 '+y(v)+'H'+x(23)+'" stroke="#dfe8ed" stroke-dasharray="4 4"/><text x="25" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>'
  }
  for(const h of width<510?[0,6,12,18,23]:[0,3,6,9,12,15,18,21,23])
    html+='<text x="'+x(h)+'" y="'+(height-7)+'" text-anchor="middle">'+hour(h)+'</text>'
  for(const s of shown){
    let path='',dots=''
    for(let h=0;h<24;h++){
      const v=value(s,h)
      if(v===null)continue
      path+=(h===0||value(s,h-1)===null?'M':'L')+x(h)+' '+y(v)+' '
      if(s.points.some(p=>p[0]===h))dots+='<circle cx="'+x(h)+'" cy="'+y(v)+'" r="3" fill="'+s.color+'" stroke="white"/>'
    }
    html+='<path d="'+path+'" stroke="'+s.color+'" fill="none" stroke-linejoin="round" stroke-width="2.6"/>'+dots
  }
  if(!shown.some(s=>s.points.length))html+='<text x="50%" y="50%" text-anchor="middle">暂无有效预报</text>'
  svg.innerHTML='<g font-size="11" fill="#64808e">'+html+'</g><g id="cursor"></g>'
}
$('plot').onpointermove=$('plot').onpointerdown=e=>{
  if(!data)return
  const h=Math.min(23,Math.max(0,Math.round((e.clientX-$('chart').getBoundingClientRect().left-35)*23/(width-55))))
  let tip=hour(h)+' · '+(past?'MW':'m/s'),markers='<path stroke="#8ca5b4" stroke-dasharray="4 3" d="M'+x(h)+' 8V'+(height-32)+'"/>'
  series.forEach((s,i)=>{
    if(!selected.has(i))return
    const v=value(s,h)
    tip+='<div><i style="background:'+s.color+'"></i>'+s.label+'<b>'+(v===null?'—':v.toFixed(2))+'</b></div>'
    if(v!==null)markers+='<circle cx="'+x(h)+'" cy="'+y(v)+'" r="4" fill="'+s.color+'" stroke="white"/>'
  })
  $('cursor').innerHTML=markers
  $('tip').innerHTML=tip
  $('tip').hidden=false
  $('tip').style.left=Math.max(0,Math.min(width-$('tip').offsetWidth,x(h)+(x(h)>width/2?-$('tip').offsetWidth-11:11)))+'px'
}
$('plot').onpointerleave=()=>{$('tip').hidden=true;if($('cursor'))$('cursor').replaceChildren()}
$('choice').onchange=e=>{
  if(past)day=e.target.value
  else{
    mode=e.target.value
    if(mode!=='custom')selected=new Set(mode==='all'?series.map((_,i)=>i):[0,2,3])
  }
  render()
}
function change(toPast){
  past=toPast;mode='compare';selected=new Set(past?[0,1,2]:[0,2,3]);render()
}
$('live').onclick=()=>change(false)
$('past').onclick=()=>change(true)
async function refresh(){
  $('refresh').disabled=true
  try{
    const r=await fetch('data.json',{cache:'no-store'})
    if(!r.ok)throw Error()
    data=await r.json()
    $('error').hidden=true
    render()
  }catch{
    $('error').hidden=false
    $('error').textContent='数据更新失败，请检查连接后刷新。'+(data?'当前显示上次快照。':'')
  }finally{$('refresh').disabled=false}
}
$('refresh').onclick=refresh
window.onresize=draw
refresh()
setInterval(refresh,60000)
