const $ = id => document.getElementById(id)
const names = ['IFS 12Z','AIFS 12Z','AIFS 18Z','GFS 18Z','GEFS 18Z','IFS ENS 00Z','AIFS ENS 12Z']
const colors = ['#38BDF8','#94A3B8','#9ED6EF','#FFFFFF','#547C9C','#CFD6E0','#598DC4']
const pad = n => String(n).padStart(2,'0')
const local = iso => iso ? iso.slice(5,16).replace('T',' ') : '—'
const clock = () => new Date(Date.now()+28800000).toISOString()
const hour = n => pad((n+24)%24)+':00'
let data, section=null, evaluating=false, past=false, power=true, series=[], selected=new Set([0,1]), day='', mode='compare'
let x, y, width, height
function updateTime(){
  const now=clock()
  $('clock').innerHTML='<span>'+now.slice(0,10)+'</span> '+now.slice(11,19)+' <small>CST</small>'
}
updateTime()
setInterval(updateTime,1000)
function stat(label,value,suffix='',caption='',limit=0){
  const gauge=limit?arcGauge(value,limit,suffix):''
  return '<div class="stat">'+gauge+'<div><span>'+label+'</span>'+(caption?micro(caption):'')+
    '<b>'+value+'</b><small>'+suffix+'</small></div></div>'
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
  $('badge').textContent=!current?'GFS 18Z · 已过期':f?'GFS 18Z':'GFS 18Z · 待补齐'
  $('badge').className='badge'+(!current?' warn':!f?' critical':'')
  $('desc').textContent='目标日 '+target
  $('heading').textContent='逐小时功率曲线'
  $('sub').textContent='北京时间 00:00 – 23:00 · 选择主模型查看全天统计'
  $('side').textContent='出力概览'
  $('sideNote').textContent='气象输入不足，暂不生成预测'
  $('note').textContent='仅使用目标日前一天 08:45 前收到的完整 GFS 18Z 预报。'
  $('choice').hidden=true
  $('models').hidden=!f
  $('stats').innerHTML=''
  series=[]
  if(!f)return
  for(const button of $('models').children)button.setAttribute('aria-pressed',button.dataset.model===primary)
  const values=f.curves[primary],peak=Math.max(...values),low=Math.min(...values)
  // Use the full-day chart scale as the reference, never a plant capacity.
  const limit=5*Math.ceil(Math.max(1,...Object.keys(liveNames).flatMap((key,i)=>selected.has(i)?f.curves[key]:[]))/5)
  $('stats').innerHTML=stat('预计发电量',(mean(values)*24).toFixed(1),'MWh','ENERGY',limit*24)+
    stat('平均功率',mean(values).toFixed(1),'MW','AVG POWER',limit)+stat('最高功率',peak.toFixed(1),'MW','PEAK POWER',limit)
  series=Object.keys(liveNames).map((k,i)=>({label:liveNames[k],color:i?'#8298B0':'#D4EFFF',dash:i===1,points:points(f.curves[k])}))
  $('side').textContent='模型可信度'
  $('sideNote').textContent=liveNames[primary]+' · GEN '+local(f.generated)
  const items=[['峰值时段',hour(values.indexOf(peak)),peak],['低谷时段',hour(values.indexOf(low)),low]]

  const c=f.confidence?.[primary]
  $('list').innerHTML=confidencePanel(c)+items.map(([label,time,v])=>
    pair(label+'　'+time,v.toFixed(2)+' MW')).join('')+
    '<p class="note">TRAIN SAMPLES: '+f.samples.toLocaleString()+' H · CUTOFF '+f.trainEnd+'</p><button class="jumpOps" data-open="advice">查看算法推荐 ↗</button>'
  $('note').textContent='气象驱动研究试算 · 未考虑临时停机与限电 · 时间均为北京时间，Z 表示世界时'
}
function renderHistory(){
  const spec=tasks[task],history=cache[task][lead],days=Object.keys(history)
  if(!history[day])day=days.at(-1)
  const r=history[day]
  const models={...spec.models}
  const duplicate=task==='medium'&&days.every(d=>{
    const row=history[d]
    // Ignore sub-micro-point noise only when both the pass flag and hourly curves match.
    const {V33,V2}=row.scores
    return Math.abs(V33-V2)<1e-6&&(V33>=60)===(V2>=60)&&row.curves.V33.every((v,i)=>v===row.curves.V2[i])
  })
  if(duplicate)delete models.V2
  if(!models[algorithm])algorithm='all'
  const horizon=task==='ultra'?'提前 '+lead+' 分钟':'D+'+lead
  $('title').textContent=spec.title+'功率回放 · '+horizon
  $('desc').textContent=days[0]+' 至 '+days.at(-1)+' · '+days.length+' 个共同完整日'
  switches('task',['ultra','day','medium'].map(key=>[key,tasks[key].title]),task)
  $('leadBox').hidden=task==='day'
  $('days').hidden=task!=='medium'
  $('minutes').hidden=task!=='ultra'
  if(task==='medium')switches('days',Array.from({length:7},(_,i)=>[String(i+1),'D+'+(i+1)]),String(lead))
  if(task==='ultra'){
    const slider=$('lead')
    slider.value=lead
    slider.style.setProperty('--position',(lead-slider.min)/(slider.max-slider.min)*100+'%')
    $('duration').textContent=lead+' 分钟'
    slider.setAttribute('aria-valuetext',lead+' 分钟')
    $('prev').disabled=lead<=Number(slider.min)
    $('next').disabled=lead>=Number(slider.max)
  }
  switches('algorithm',[['all','全部对比'],...Object.entries(models)],algorithm)
  const keys=Object.keys(models).filter(k=>algorithm==='all'||algorithm===k)
  if(evaluating){
    renderReview(history,days,keys,models,horizon)
    return
  }
  $('choice').innerHTML=days.reverse().map(d=>option(d,d)).join('')
  $('choice').value=day
  $('stats').innerHTML=keys.map(k=>stat(models[k]+' · 日准确率',scoreLabel(r.scores[k]),'%')).join('')
  $('heading').textContent='预测与实测 · MW'
  $('sub').textContent='目标日 '+day+' · 场站总功率小时均值'
  series=[{label:'实测',color:'#edf7ff',points:points(r.actual)},...keys.map(k=>({
    label:models[k],color:colors[Object.keys(models).indexOf(k)],dash:Object.keys(models).indexOf(k)===1,points:points(r.curves[k])
  }))]
  $('side').textContent=spec.title+'模型 · '+horizon
  $('sideNote').textContent=day+' · 单日误差'+(duplicate?' · 相同预测已合并':'')
  for(const k of keys){
    const errors=r.curves[k].map((v,i)=>v-r.actual[i])
    $('list').innerHTML+='<div class="source"><strong>'+models[k]+'</strong><span>'+scoreLabel(r.scores[k])+'%</span><small>小时 MAE</small><b>'+mean(errors.map(Math.abs)).toFixed(2)+' MW</b><small>小时 RMSE</small><b>'+Math.sqrt(mean(errors.map(e=>e*e))).toFixed(2)+' MW</b></div>'
  }
  $('list').innerHTML+='<p class="note">日准确率采用原生 10 分钟研究代理评分，图表和误差按小时均值展示。</p>'
  $('note').textContent=task==='ultra'?'曲线汇集目标日各时刻提前 '+lead+' 分钟发布的滚动预测。单一提前量的日分与全部提前量综合分不同。':
    '选择目标日查看提前 '+lead+' 天发布的整日预测。切换算法可单独查看或叠加对比。'
}

function render(){
  if(!data)return
  $('operations').className=section?'on':''
  $('ops').hidden=!section
  if(section){
    for(const id of ['power','past','live','evaluate'])$(id).className=''
    for(const id of ['controls','analysis','dashboard'])$(id).hidden=true
    $('mission').textContent=''
    renderOperations()
    return
  }
  document.body.dataset.tab=power?'power':past?'past':'live'
  const {target,checked,sources}=data
  $('mission').innerHTML=power?'TARGET <b>'+target+'</b>　·　MODE <span>METEO-DRIVEN</span>':''
  $('models').hidden=true
  $('choice').hidden=false
  $('controls').hidden=!past
  $('power').className=power?'on':''
  const count=sources.filter(s=>s.points.length===s.expected).length
  const total=sources.reduce((v,s)=>v+s.expected,0)
  const ready=sources.reduce((v,s)=>v+s.points.length,0)
  const latest=sources.map(s=>s.received).filter(Boolean).sort().at(-1)
  const current=target>clock().slice(0,10)
  $('live').className=past||power?'':'on'
  $('past').className=past&&!evaluating?'on':''
  $('evaluate').className=evaluating?'on':''
  $('analysis').hidden=!evaluating
  $('dashboard').hidden=evaluating
  $('badge').className='badge'+(past?' archive':!current?' warn':count<7?' critical':'')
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
      $('list').innerHTML+='<div class="source"><strong>'+names[i]+'</strong><span class="status '+(ok?'':'critical')+'">'+s.points.length+' / '+s.expected+'</span><small>起报 '+local(s.issued)+'</small><small>到达 '+local(s.received)+'</small></div>'
    })
    $('note').textContent='数据来自 ECMWF 与 NOAA。时次间线性插值，缺测留空。IFS ENS 使用集合平均风速，GEFS 与 AIFS ENS 使用控制成员，其余展示中心格点。到达记录包含跨日边界时次。'
  }
  if(evaluating)return
  instruments()
  $('title').innerHTML+=micro(power?'DAY-AHEAD TELEMETRY':past?'POWER REPLAY':'WIND FORECAST')
  $('side').innerHTML+=micro(power&&data.forecast?'CONFIDENCE TELEMETRY':past?'ERROR METRICS':power?'POWER':'NWP ARRIVALS')
  if(power&&data.forecast?.confidence?.[primary]?.probability!=null)
    $('side').innerHTML+='<span class="flag">历史达标率</span>'
  $('heading').innerHTML+=micro(power?'HOURLY POWER PROFILE (MW)':past?'MEASURED / FORECAST':'100M WIND')
  $('legend').innerHTML=series.map((s,i)=>'<button class="key '+(s.dash?'dashed ':'')+(selected.has(i)?'':'off')+'" aria-pressed="'+selected.has(i)+'" style="--c:'+s.color+'"><i></i>'+s.label+'</button>').join('')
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
  if(evaluating||section)return
  const svg=$('chart')
  $('tip').hidden=true
  width=svg.clientWidth; height=svg.clientHeight
  const shown=series.filter((s,i)=>selected.has(i))
  const peak=Math.max(1,...shown.flatMap(s=>s.points.map(p=>p[1])))
  const floor=Math.min(0,...shown.flatMap(s=>s.points.map(p=>p[1])))
  const step=Math.ceil((peak-floor)/5)
  const low=Math.floor(floor/step)*step, high=Math.ceil(peak/step)*step
  x=h=>35+h*(width-55)/23
  const inset=power&&high-peak<step*.5?26:10
  const focus=power?data?.forecast?.curves[primary]:null
  const trough=Math.min(...shown.flatMap(s=>s.points.map(p=>p[1])))
  const bottom=focus&&trough<step?54:30
  y=v=>inset+(high-v)*(height-bottom-inset)/(high-low)
  let html='<defs><linearGradient id="under" x2="0" y2="1"><stop stop-color="#38BDF8" stop-opacity=".15"/><stop offset="1" stop-color="#38BDF8" stop-opacity="0"/></linearGradient></defs>'
  for(let v=low;v<=high;v+=step){
    html+='<path d="M35 '+y(v)+'H'+x(23)+'" stroke="white" stroke-opacity=".04"/><text x="25" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>'
  }
  for(const h of width<510?[0,6,12,18,23]:[0,3,6,9,12,15,18,21,23])
    html+='<text x="'+x(h)+'" y="'+(height-7)+'" text-anchor="middle">'+hour(h)+'</text>'
  for(const s of shown){
    let path=''
    for(let h=0;h<24;h++){
      const v=value(s,h)
      if(v===null)continue
      path+=(h===0||value(s,h-1)===null?'M':'L')+x(h)+' '+y(v)+' '
    }
    if(power&&!s.dash&&path)
      html+='<path d="'+path+'L'+x(23)+' '+y(low)+'H'+x(0)+'Z" fill="url(#under)"/>'
    html+='<path d="'+path+'" stroke="'+s.color+'" fill="none" stroke-linejoin="round" '+
      (s.dash?'stroke-width="1.5" stroke-dasharray="6 5"':'stroke-width="2"')+'/>'
  }
  if(focus){
    const values=focus
    for(const [v,dir] of [[Math.max(...values),-1],[Math.min(...values),1]]){
      const h=values.indexOf(v),px=x(h),py=y(v),sign=px>width-165?-1:1
      const end=px+sign*13,ty=y(dir<0?peak:trough)+dir*19
      html+='<path d="M'+px+' '+py+'L'+end+' '+ty+'h'+sign*7+'" stroke="#94A3B8" fill="none"/>'+
        '<text class="extreme" x="'+(end+sign*11)+'" y="'+(ty+4)+'" text-anchor="'+(sign>0?'start':'end')+'">'+(width>480?(dir<0?'PEAK ':'MIN '):'')+hour(h)+' · '+v.toFixed(2)+' MW</text>'
    }
  }
  if(!shown.some(s=>s.points.length))html+='<text x="50%" y="50%" text-anchor="middle">暂无有效预报</text>'
  svg.innerHTML='<g font-size="11" fill="#94A3B8">'+html+'</g><g id="cursor"></g>'
}
$('plot').onpointermove=$('plot').onpointerdown=e=>{
  if(!data)return
  const h=Math.min(23,Math.max(0,Math.round((e.clientX-$('chart').getBoundingClientRect().left-35)*23/(width-55))))
  let tip=power?hour(h)+' CST　 '+micro('TELEMETRY'):hour(h)+' · '+(past?'MW':'m/s'),markers='<path stroke="#8ca5b4" stroke-dasharray="4 3" d="M'+x(h)+' 8V'+(height-32)+'"/>'
  series.forEach((s,i)=>{
    if(!selected.has(i))return
    const v=value(s,h)
    if(power)tip+='<div>'+(i?'SPLINE':'GBDT')+'<b>'+v.toFixed(2)+' MW</b></div>'
    else tip+='<div><i style="background:'+s.color+'"></i>'+s.label+'<b>'+(v===null?'—':v.toFixed(2))+'</b></div>'
    if(v!==null)markers+='<circle cx="'+x(h)+'" cy="'+y(v)+'" r="2.5" fill="'+s.color+'" />'
  })
  document.querySelectorAll('.heat .lit').forEach(cell=>cell.classList.remove('lit'))
  document.querySelectorAll('.heat [data-h="'+h+'"]').forEach(cell=>cell.classList.add('lit'))
  $('cursor').innerHTML=markers
  if(power&&data.forecast&&selected.size===2){
    const {LightGBM,Spline}=data.forecast.curves
    tip+='<div class="delta">Δ DIV<b>'+Math.abs(LightGBM[h]-Spline[h]).toFixed(2)+' MW</b></div>'
  }
  $('tip').innerHTML=tip
  $('tip').hidden=false
  $('tip').style.left=Math.max(0,Math.min(width-$('tip').offsetWidth,x(h)+(x(h)>width/2?-$('tip').offsetWidth-11:11)))+'px'
}
$('plot').onpointerleave=()=>{document.querySelectorAll('.heat .lit').forEach(cell=>cell.classList.remove('lit'));$('tip').hidden=true;if($('cursor'))$('cursor').replaceChildren()}
for(const button of $('models').children)button.onclick=()=>{
  primary=button.dataset.model
  selected=new Set([0,1])
  render()
}
$('choice').onchange=e=>{
  if(past)day=e.target.value
  else{
    mode=e.target.value
    if(mode!=='custom')selected=new Set(mode==='all'?series.map((_,i)=>i):[0,2,3])
  }
  render()
}
let request=0
let sliderTimer
async function change(tab,nextTask=task,nextLead=nextTask===task?lead:{ultra:60,day:1,medium:7}[nextTask]){
  clearTimeout(sliderTimer)
  const id=++request
  $('operations').textContent='运行分析'
  const historical=tab==='past'||tab==='evaluate'
  $('past').textContent='功率回放'
  if(historical&&!cache[nextTask]?.[nextLead]){
    $('past').textContent='载入中…'
    try{
      const key=nextTask==='day'?'day':nextTask+'-'+nextLead
      const chunk=await loadPanel(key)
      if(!chunk[nextLead])throw Error()
      cache[nextTask]??={}
      cache[nextTask][nextLead]=chunk[nextLead]
    }catch{
      if(id!==request)return
      $('error').hidden=false
      if(past)render()
      $('error').textContent='回放数据未加载，请重新选择任务。'
      return
    }finally{if(id===request)$('past').textContent='功率回放'}
  }
  if(id!==request)return
  if(nextTask!==task){
    task=nextTask
    algorithm='all'
  }
  lead=nextLead
  if(historical)$('error').hidden=true
  section=null
  evaluating=tab==='evaluate'
  past=historical;power=tab==='power';mode='compare'
  selected=new Set(power?[0,1]:past?[0,1,2,3]:[0,2,3])
  render()
}
setupReview()
setupOperations()
$('help').onclick=()=>$('guide').showModal()
for(const tab of ['power','live','past','evaluate'])$(tab).onclick=()=>change(tab)
// Keep focused buttons and the slider mounted while the chart updates.
function switches(id,options,active){
  const group=$(id)
  const signature=JSON.stringify(options)
  if(group.dataset.options!==signature){
    group.replaceChildren(...options.map(([key,label])=>{
      const button=document.createElement('button')
      button.value=key
      button.textContent=label
      return button
    }))
    group.dataset.options=signature
  }
  for(const button of group.children)button.setAttribute('aria-pressed',button.value===active)
}
$('task').onclick=e=>{if(e.target.value)change(evaluating?'evaluate':'past',e.target.value)}
$('algorithm').onclick=e=>{
  if(e.target.value){algorithm=e.target.value;change(evaluating?'evaluate':'past')}
}
function chooseLead(value){
  if(!Number.isInteger(value)||value<1||value>(task==='medium'?7:240))return
  change(evaluating?'evaluate':'past',task,value)
}
$('days').onclick=e=>chooseLead(Number(e.target.value))
$('lead').oninput=e=>{
  const value=e.target.valueAsNumber
  clearTimeout(sliderTimer)
  ++request
  $('duration').textContent=value+' 分钟'
  e.target.style.setProperty('--position',(value-10)/230*100+'%')
  sliderTimer=setTimeout(()=>chooseLead(value),140)
}
$('prev').onclick=()=>chooseLead($('lead').valueAsNumber-10)
$('next').onclick=()=>chooseLead($('lead').valueAsNumber+10)
let lastPayload='',lastDate=''
async function refresh(){
  if($('refresh').disabled)return
  $('refresh').disabled=true
  try{
    const payload=await readSnapshot('data'),today=clock().slice(0,10)
    $('error').hidden=true
    if(payload===lastPayload&&lastDate===today)return
    data=JSON.parse(payload)
    render()
    lastPayload=payload
    lastDate=today
  }catch{
    $('error').hidden=false
    $('error').textContent='数据更新失败，请检查连接后刷新。'+(data?'当前显示上次快照。':'')
  }finally{$('refresh').disabled=false}
}
$('refresh').onclick=refresh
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
window.addEventListener('online',()=>{if(!document.hidden)refresh()})
setInterval(()=>{if(!document.hidden&&navigator.onLine)refresh()},60000)
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()})
