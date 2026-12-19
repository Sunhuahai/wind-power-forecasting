const $ = id => document.getElementById(id)
const names = ['IFS 12Z','AIFS 12Z','AIFS 18Z','GFS 18Z','GEFS 18Z','IFS ENS 00Z','AIFS ENS 12Z']
const colors = ['#4ae9ff','#93aaff','#bf95ff','#ffbc65','#ff84ae','#55edb8','#edec88']
const pad = n => String(n).padStart(2,'0')
const local = iso => iso ? iso.slice(5,16).replace('T',' ') : '—'
const clock = () => new Date(Date.now()+28800000).toISOString()
const hour = n => pad((n+24)%24)+':00'
let data, past=false, power=true, series=[], selected=new Set([0,1]), day='', mode='compare'
let x, y, width, height
function updateTime(){
  $('clock').innerHTML='北京时间 <b>'+clock().slice(11,19)+'</b>'
}
updateTime()
setInterval(updateTime,1000)
function stat(label,value,suffix=''){
  return '<div class="stat"><span>'+label+'</span><b>'+value+'</b><small>'+suffix+'</small></div>'
}
const cache = {}
const tasks = {
  day:{title:'日前',models:{V38:'多源时序融合',V6:'集合风场融合'}},
  ultra:{title:'超短期',models:{V7:'空间风场网络',V2:'历史功率融合'}},
  medium:{title:'中期',models:{V33:'分时效加权融合',V40:'时序注意力融合',V2:'GFS 固定融合'}}
}
const liveNames={LightGBM:'风速梯度树',Spline:'风速样条曲线'}
const mean=values=>values.reduce((a,b)=>a+b,0)/values.length
const option=(key,label)=>'<option value="'+key+'">'+label+'</option>'
const points=values=>values.map((v,h)=>[h,v])
let task='day',lead=1,algorithm='all',primary='LightGBM'
function renderForecast(){
  const {forecast:f,target}=data
  const current=target>clock().slice(0,10)
  $('title').textContent=target.slice(5,7)+' 月 '+target.slice(-2)+' 日功率预测'
  $('badge').textContent=!current?'快照已过期 · 等待更新':f?'气象驱动 · 研究试算':'等待完整 GFS 预报'
  $('badge').className='badge'+(!current||!f?' warn':'')
  $('desc').textContent=target+' · 场站总功率 · GFS 18Z'
  $('heading').textContent='逐小时功率 · MW'
  $('sub').textContent='北京时间 00:00 – 23:00 · 选择主模型查看全天统计'
  $('side').textContent='出力概览'
  $('sideNote').textContent='气象输入不足，暂不生成预测'
  $('note').textContent='仅使用目标日前一天 08:45 前收到的完整 GFS 18Z 预报。'
  $('choice').hidden=!f
  $('stats').innerHTML=''
  series=[]
  if(!f)return
  $('choice').innerHTML=Object.entries(liveNames).map(([k,v])=>option(k,v)).join('')
  $('choice').value=primary
  const values=f.curves[primary],peak=Math.max(...values),low=Math.min(...values)
  $('stats').innerHTML=stat('预计发电量',(mean(values)*24).toFixed(1),'MWh')+
    stat('平均功率',mean(values).toFixed(1),'MW')+stat('最高功率',peak.toFixed(1),'MW')
  series=Object.keys(liveNames).map((k,i)=>({label:liveNames[k],color:['#44efff','#a995ff'][i],points:points(f.curves[k])}))
  $('side').textContent=liveNames[primary]+' · 出力概览'
  $('sideNote').textContent='生成于 '+local(f.generated)+' · 目标日 '+target
  const items=[['峰值时段',hour(values.indexOf(peak)),peak],['低谷时段',hour(values.indexOf(low)),low]]

  const c=f.confidence?.[primary]
  const confidence=dial(c)
  $('list').innerHTML=confidence+items.map(([label,time,v])=>'<div class="source"><strong>'+time+'</strong><b>'+v.toFixed(2)+' MW</b><small>'+label+'</small></div>').join('')+
    '<p class="note">使用 '+f.samples.toLocaleString()+' 个历史小时拟合，训练截至 '+f.trainEnd+'。模型未接入实时 SCADA，未考虑临时停机与限电。</p>'
  $('note').textContent='两套模型均使用 100 米风速、风向分量与时刻。主模型决定上方统计，另一条曲线用于对比。结果仅供研究演示。'
}
function renderHistory(){
  const spec=tasks[task],history=cache[task][lead],days=Object.keys(history)
  if(!history[day])day=days.at(-1)
  const r=history[day]
  const models={...spec.models}
  const duplicate=task==='medium'&&days.every(d=>{
    const row=history[d]
    return row.scores.V33===row.scores.V2&&row.curves.V33.every((v,i)=>v===row.curves.V2[i])
  })
  if(duplicate)delete models.V2
  if(!models[algorithm])algorithm='all'
  const horizon=task==='ultra'?'提前 '+lead+' 分钟':'D+'+lead
  $('title').textContent=spec.title+'功率回放 · '+horizon
  $('desc').textContent=days[0]+' 至 '+days.at(-1)+' · '+days.length+' 个共同完整日'
  $('controls').hidden=false
  $('leadBox').hidden=task==='day'
  $('lead').innerHTML=Object.keys(cache[task]).map(k=>option(k,task==='ultra'?k+' 分钟':'D+'+k)).join('')
  $('lead').value=lead
  $('task').value=task
  $('algorithm').innerHTML=option('all','全部对比')+Object.entries(models).map(([k,v])=>option(k,v)).join('')
  $('algorithm').value=algorithm
  $('choice').innerHTML=days.reverse().map(d=>option(d,d)).join('')
  $('choice').value=day
  const keys=Object.keys(models).filter(k=>algorithm==='all'||algorithm===k)
  $('stats').innerHTML=keys.map(k=>stat(models[k]+' · 日准确率',r.scores[k].toFixed(2),'%')).join('')
  $('heading').textContent='预测与实测 · MW'
  $('sub').textContent='目标日 '+day+' · 场站总功率小时均值'
  series=[{label:'实测',color:'#edf7ff',points:points(r.actual)},...keys.map(k=>({
    label:models[k],color:['#39e4ff','#ffbe64','#a995ff'][Object.keys(models).indexOf(k)],points:points(r.curves[k])
  }))]
  $('side').textContent=spec.title+'模型 · '+horizon
  $('sideNote').textContent=day+' · 单日误差'+(duplicate?' · 相同预测已合并':'')
  for(const k of keys){
    const errors=r.curves[k].map((v,i)=>v-r.actual[i])
    $('list').innerHTML+='<div class="source"><strong>'+models[k]+'</strong><span>'+r.scores[k].toFixed(2)+'%</span><small>小时 MAE</small><b>'+mean(errors.map(Math.abs)).toFixed(2)+' MW</b><small>小时 RMSE</small><b>'+Math.sqrt(mean(errors.map(e=>e*e))).toFixed(2)+' MW</b></div>'
  }
  $('list').innerHTML+='<p class="note">日准确率采用原生 10 分钟研究代理评分，图表和误差按小时均值展示。</p>'
  $('note').textContent=task==='ultra'?'曲线汇集目标日各时刻提前 '+lead+' 分钟发布的滚动预测。单一提前量的日分与全部提前量综合分不同。':
    '选择目标日查看提前 '+lead+' 天发布的整日预测。切换算法可单独查看或叠加对比。'
}

function render(){
  if(!data)return
  const {target,checked,sources}=data
  $('choice').hidden=false
  $('controls').hidden=true
  $('power').className=power?'on':''
  const count=sources.filter(s=>s.points.length===s.expected).length
  const total=sources.reduce((v,s)=>v+s.expected,0)
  const ready=sources.reduce((v,s)=>v+s.points.length,0)
  const latest=sources.map(s=>s.received).filter(Boolean).sort().at(-1)
  const current=target>clock().slice(0,10)
  $('live').className=past||power?'':'on'
  $('past').className=past?'on':''
  $('badge').className='badge'+(!past&&(!current||count<7)?' warn':'')
  $('badge').textContent=past?'历史回放 · 验证集':!current?'快照已过期 · 等待更新':count===7?'日前气象 · 已到齐':'日前气象 · 等待补齐'
  $('title').textContent=past?'功率预测回放':target.slice(5,7)+' 月 '+target.slice(-2)+' 日风速预报'
  $('desc').textContent=target+' · 多源气象预报'
  $('foot').textContent=past?'研究代理结果 · 未接入实时场站功率':'每日自动采集与复核  05:00 · 07:30 · 08:15 · 08:30'
  $('list').replaceChildren()
  if(power)renderForecast()
  else if(past)renderHistory()
  else{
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
  instruments()
  $('legend').innerHTML=series.map((s,i)=>'<button class="key '+(selected.has(i)?'':'off')+'" aria-pressed="'+selected.has(i)+'" style="--c:'+s.color+'"><i></i>'+s.label+'</button>').join('')
  Array.from($('legend').children).forEach((button,i)=>button.onclick=()=>{
    if(selected.has(i)&&series.filter((_,j)=>selected.has(j)).length===1)return
    if(selected.has(i))selected.delete(i);else selected.add(i)
    if(!past&&!power)mode='custom'
    if(power&&!selected.has(Object.keys(liveNames).indexOf(primary)))primary=Object.keys(liveNames)[[...selected][0]]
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
  let html='<defs><linearGradient id="under" x2="0" y2="1"><stop stop-color="'+(shown[0]?.color||'#00bcff')+'" stop-opacity=".29"/><stop offset="1" stop-color="#0574ff" stop-opacity=".015"/></linearGradient><pattern id="dots" patternUnits="userSpaceOnUse" width="4" height="4"><circle cx="1" cy="1" r=".72" fill="#7edbff" opacity=".32"/></pattern></defs>'
  for(let i=0;i<24;i+=3)html+='<path d="M'+x(i)+' 12V'+y(low)+'" stroke="#153856"/>'
  for(let v=low;v<=high;v+=step){
    html+='<path d="M35 '+y(v)+'H'+x(23)+'" stroke="#254766" stroke-dasharray="4 4"/><text x="25" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>'
  }
  for(const h of width<510?[0,6,12,18,23]:[0,3,6,9,12,15,18,21,23])
    html+='<text x="'+x(h)+'" y="'+(height-7)+'" text-anchor="middle">'+hour(h)+'</text>'
  for(const s of shown){
    let path='',dots=''
    for(let h=0;h<24;h++){
      const v=value(s,h)
      if(v===null)continue
      path+=(h===0||value(s,h-1)===null?'M':'L')+x(h)+' '+y(v)+' '
      if(s.points.some(p=>p[0]===h))dots+='<circle cx="'+x(h)+'" cy="'+y(v)+'" r="2.7" fill="#041c35" stroke="'+s.color+'" stroke-width="1.6"/>'
    }
    if(s===shown[0]&&path&&s.points.length===24&&s.points[0][0]===0)
      html+='<path d="'+path+'L'+x(23)+' '+y(low)+'H'+x(0)+'Z" fill="url(#under)"/><path class="dust" d="'+path+'L'+x(23)+' '+y(low)+'H'+x(0)+'Z" fill="url(#dots)"/>'
    html+='<path d="'+path+'" stroke="'+s.color+'" fill="none" class="trace" stroke-linejoin="round" stroke-width="2.3"/>'+dots
  }
  if(!shown.some(s=>s.points.length))html+='<text x="50%" y="50%" text-anchor="middle">暂无有效预报</text>'
  svg.innerHTML='<g font-size="11" fill="#90b2d3">'+html+'</g><g id="cursor"></g>'
}
$('plot').onpointermove=$('plot').onpointerdown=e=>{
  if(!data)return
  const h=Math.min(23,Math.max(0,Math.round((e.clientX-$('chart').getBoundingClientRect().left-35)*23/(width-55))))
  let tip=hour(h)+' · '+(past||power?'MW':'m/s'),markers='<path stroke="#8ca5b4" stroke-dasharray="4 3" d="M'+x(h)+' 8V'+(height-32)+'"/>'
  series.forEach((s,i)=>{
    if(!selected.has(i))return
    const v=value(s,h)
    tip+='<div><i style="background:'+s.color+'"></i>'+s.label+'<b>'+(v===null?'—':v.toFixed(2))+'</b></div>'
    if(v!==null)markers+='<circle cx="'+x(h)+'" cy="'+y(v)+'" r="4" fill="'+s.color+'" stroke="white"/>'
  })
  document.querySelectorAll('.heat .lit').forEach(cell=>cell.classList.remove('lit'))
  document.querySelectorAll('.heat [data-h="'+h+'"]').forEach(cell=>cell.classList.add('lit'))
  $('cursor').innerHTML=markers
  $('tip').innerHTML=tip
  $('tip').hidden=false
  $('tip').style.left=Math.max(0,Math.min(width-$('tip').offsetWidth,x(h)+(x(h)>width/2?-$('tip').offsetWidth-11:11)))+'px'
}
$('plot').onpointerleave=()=>{document.querySelectorAll('.heat .lit').forEach(cell=>cell.classList.remove('lit'));$('tip').hidden=true;if($('cursor'))$('cursor').replaceChildren()}
$('choice').onchange=e=>{
  if(power){primary=e.target.value;selected=new Set([0,1])}
  else if(past)day=e.target.value
  else{
    mode=e.target.value
    if(mode!=='custom')selected=new Set(mode==='all'?series.map((_,i)=>i):[0,2,3])
  }
  render()
}
let request=0
async function change(tab,nextTask=task){
  const id=++request
  if(tab==='past'&&!cache[nextTask]){
    $('past').textContent='载入中…'
    try{
      const r=await fetch(nextTask+'.json')
      if(!r.ok)throw Error()
      cache[nextTask]=await r.json()
    }catch{
      $('error').hidden=false
      $('error').textContent='回放数据未加载，请重新选择任务。'
      $('task').value=task
      return
    }finally{$('past').textContent='功率回放'}
  }
  if(id!==request)return
  if(nextTask!==task){
    task=nextTask
    lead={ultra:60,day:1,medium:7}[task]
    algorithm='all'
  }
  past=tab==='past';power=tab==='power';mode='compare'
  selected=new Set(power?[0,1]:past?[0,1,2,3]:[0,2,3])
  render()
}
for(const tab of ['power','live','past'])$(tab).onclick=()=>change(tab)
$('task').onchange=e=>change('past',e.target.value)
$('lead').onchange=e=>{lead=Number(e.target.value);change('past')}
$('algorithm').onchange=e=>{algorithm=e.target.value;change('past')}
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
// Generate a single static texture. No per-frame noise or external image requests.
function setupTexture(){
  const tile=document.createElement('canvas')
  tile.width=tile.height=192
  const ctx=tile.getContext('2d')
  if(!ctx){$('texture').hidden=true;return}
  const pixels=ctx.createImageData(tile.width,tile.height)
  for(let i=0;i<pixels.data.length;i+=4){
    const light=Math.random()>.5
    pixels.data[i]=light?108:0
    pixels.data[i+1]=light?189:3
    pixels.data[i+2]=light?255:14
    pixels.data[i+3]=Math.random()*(light?15:52)
  }
  ctx.putImageData(pixels,0,0)
  document.documentElement.style.setProperty('--noise','url('+tile.toDataURL()+')')
  function setTexture(enabled){
    document.body.classList.toggle('film',enabled)
    $('texture').setAttribute('aria-pressed',String(enabled))
  }
  let enabled=true
  try{enabled=localStorage.getItem('screen-grain')!=='off'}catch{}
  setTexture(enabled)
  $('texture').onclick=()=>{
    enabled=!enabled
    setTexture(enabled)
    try{localStorage.setItem('screen-grain',enabled?'on':'off')}catch{}
  }
}
setupTexture()
$('scene').innerHTML=landscape()
$('full').onclick=async()=>{
  try{
    if(document.fullscreenElement)await document.exitFullscreen()
    else await document.documentElement.requestFullscreen()
  }catch{
    $('error').hidden=false
    $('error').textContent='当前浏览器不支持全屏。'
  }
}
if(!document.fullscreenEnabled)$('full').hidden=true
new ResizeObserver(draw).observe($('plot'))
refresh()
setInterval(refresh,60000)
