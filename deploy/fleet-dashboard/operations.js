const areas={units:'单机总览',events:'限电识别',meteo:'气象评估',advice:'算法推荐',logs:'运行记录'}
const opsState={date:'',unit:0,model:'V38',month:'all',log:'collection',metric:'mae'}
const pendingLoads=new Map()
// Time out stalled bodies too. Retry a transient failure once, never retry auth errors.
async function readSnapshot(key){
  for(let attempt=0;attempt<2;attempt++){
    const controller=new AbortController()
    const timeout=setTimeout(()=>controller.abort(),12000)
    let response
    try{
      response=await fetch(key+'.json',{credentials:'include',signal:controller.signal})
      if(!response.ok)throw Error()
      return await response.text()
    }catch(error){
      if(attempt||!navigator.onLine||(response&&!response.ok&&response.status<500))throw error
    }finally{clearTimeout(timeout)}
    await new Promise(resolve=>setTimeout(resolve,400))
  }
}
async function loadPanel(key){
  if(cache[key])return cache[key]
  if(!pendingLoads.has(key)){
    const load=readSnapshot(key).then(text=>cache[key]=JSON.parse(text))
      .finally(()=>pendingLoads.delete(key))
    pendingLoads.set(key,load)
  }
  return pendingLoads.get(key)
}
async function openArea(key,date=opsState.date){
  clearTimeout(sliderTimer)
  const id=++request
  $('past').textContent='功率回放'
  $('operations').textContent='载入中…'
  try{
    if(key==='units'){
      const index=await loadPanel('units-index')
      if(id!==request)return
      date=date||index.dates.at(-1)
      if(!index.rows[date]){
        const chunk=await loadPanel('units-'+date.slice(0,7))
        if(id!==request)return
        if(chunk.batch!==index.batch||!chunk.rows[date])throw Error('batch')
        Object.assign(index.rows,chunk.rows)
      }
      opsState.date=date
    }
    if(key==='events'||key==='meteo')await loadPanel('insights')
    if(id!==request)return
    section=key
    $('error').hidden=true
    render()
  }catch(error){
    if(id!==request)return
    if($('unitDate'))$('unitDate').value=opsState.date
    $('error').hidden=false
    $('error').textContent=error.message==='batch'?'回放批次已更新，请刷新页面。':'运行分析加载失败，请重新选择模块。'
  }finally{if(id===request)$('operations').textContent='运行分析'}
}
const opsHeading=(title,caption,action='')=>'<div class="row opsHead"><h1>'+title+micro(caption)+'</h1>'+action+'</div>'
const strip=items=>'<div class="strip">'+items.map(args=>stat(...args)).join('')+'</div>'
const opsTable=(cols,rows)=>'<div class="scrollTable"><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+
  '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
const jump=(key,text)=>'<button class="jumpOps" data-open="'+key+'">'+text+' ↗</button>'
const pass=(ok,text)=>'<span class="'+(ok?'status':'warn')+'">'+text+'</span>'
const stamp=t=>t.slice(0,16).replace('T',' ')
function profile(lines,scale){
  const floor=Math.floor(Math.min(0,...lines.flatMap(l=>l[1]))*10)/10
  const top=Math.max(scale||0,1,...lines.flatMap(l=>l[1]))
  const transforms=lines.map(([label,values,color,dash])=>{
    const path=values.map((v,h)=>h*500/23+','+100*(top-v)/(top-floor)).join(' ')
    return '<polyline points="'+path+'" stroke="'+color+'" fill="none" stroke-width="2" vector-effect="non-scaling-stroke" '+
      (dash?'stroke-dasharray="5 4"':'')+'><title>'+label+'</title></polyline>'
  })
  return '<div class="profileKey">'+lines.map(([name,,c])=>'<span style="--ink:'+c+'" class="modelName">'+name+'</span>').join('')+
    '</div><div class="miniChart"><small>'+top.toFixed(1)+'</small><small>'+floor.toFixed(1)+'</small><svg viewBox="0 0 500 100" preserveAspectRatio="none">'+
    transforms.join('')+'</svg></div><div class="timeAxis">'+['00','06','12','18','23'].map(t=>'<small>'+t+'</small>').join('')+'</div>'
}
function renderUnits(){
  const {dates,rows}=cache['units-index']
  const group=rows[opsState.date],pred=group[opsState.model],idx=opsState.unit
  const actual=group.actual[idx],values=pred[idx],error=values.map((v,h)=>v-actual[h])
  const label=i=>'机组 '+pad(i+1)
  const menu='<div class="switches"><div id="unitModels"></div></div><select id="unitDate" aria-label="单机回放日期">'+
    dates.slice().reverse().map(d=>option(d,d)).join('')+'</select>'
  $('workspace').innerHTML=opsHeading('匿名单机 · 日前回放','UNIT TELEMETRY',menu)+
    '<div class="opsSplit"><article><div class="row"><h2>机组总览</h2><small>左为首小时 · 右为峰值 / MW</small></div><div class="unitList">'+
    pred.map((vs,i)=>'<button data-unit="'+i+'" aria-pressed="'+(idx===i)+'"><span>'+label(i)+'</span><b data-peak="'+Math.max(...vs).toFixed(2)+'">'+vs[0].toFixed(2)+'</b><div class="ruler"><div style="width:'+100*Math.max(...vs)/Math.max(1,...pred.flat())+'%"></div></div><b>'+Math.max(...vs).toFixed(2)+'</b></button>').join('')+
    '</div></article><article><div class="row"><h2>'+label(idx)+' · 逐小时功率</h2><small>MW</small></div>'+
    strip([['预测电量',(24*mean(values)).toFixed(1),'MWh'],['峰值时刻',hour(values.indexOf(Math.max(...values)))],['小时 MAE',mean(error.map(Math.abs)).toFixed(2),'MW']])+
    profile([['实测',actual,'#fff'],['预测',values,colors[0]]])+
    '<p>每条曲线来自逐机验证预测和历史实测。匿名序号仅用于本批回放，功率按小时汇总到 0.01 MW。</p></article></div>'
  switches('unitModels',Object.entries(tasks.day.models),opsState.model)
  $('unitDate').value=opsState.date
  $('note').textContent='验证集 · '+dates.length+' 个共同完整日 · 未连接实时机组状态'
}
function renderEvents(){
  const {events,first,last}=cache.insights
  const months=[...new Set(events.map(r=>r.start.slice(0,7)))]
  const rows=events.filter(r=>opsState.month==='all'||r.start.startsWith(opsState.month))
  const options=[option('all','全部月份'),...months.map(m=>option(m,m))].join('')
  $('workspace').innerHTML=opsHeading('疑似限电筛查','CURTAILMENT REVIEW','<select aria-label="筛查月份" id="eventMonth">'+options+'</select>')+
    strip([['疑似时段',rows.length,'段'],['持续时间合计',(rows.reduce((s,r)=>s+r.minutes,0)/60).toFixed(1),'h'],['最长持续',Math.max(0,...rows.map(r=>r.minutes)),'min']])+
    '<div class="explain"><b class="warn">待核实</b>　'+first+' 至 '+last+' · 连续至少 30 分钟，至少 60% 机组同时异常。未接入调度限电指令，不能据此计算弃风或考核豁免。'+
    '<p>排除故障、维护、未发电和缺测点。风速 ≥ 6 m/s，训练期经验功率曲线预期 ≥ 额定功率的 35%，实际低于预期至少 25% 额定功率。风速与缺口仅在异常机组时点取均值。</p></div>'+
    opsTable(['开始时间','时长 / min','平均涉及比例','平均风速 / m/s','平均缺口 / 额定','判定'],rows.slice().reverse().map(r=>[
      stamp(r.start),r.minutes,r.share+'%',r.wind.toFixed(2),r.deficit.toFixed(1)+'%',pass(false,'疑似')]))
  $('eventMonth').value=opsState.month
  $('note').textContent='十分钟历史筛查 · 场站同步低出力也可能与其他运行约束有关'
}
function renderMeteo(){
  const {weather:w,first,last}=cache.insights
  const metrics={mae:'MAE',rmse:'RMSE',bias:'偏差'}
  const key=opsState.metric
  const list=data.sources.map((s,i)=>({name:names[i],m:w.metrics[s.name],points:s.points.length,total:s.expected}))
  const valid=list.filter(x=>x.m).sort((a,b)=>Math.abs(a.m[key])-Math.abs(b.m[key]))
  const max=Math.max(.01,...valid.map(x=>Math.abs(x.m[key])))
  $('workspace').innerHTML=opsHeading('气象源评估','WIND VERIFICATION','<div class="switches"><div id="weatherMetric"></div></div>')+
    strip([['共同小时',w.common,'h'],['可评估来源',valid.length,'/ '+list.length],['历史参照',w.observed,'h']])+
    '<div class="opsSplit"><article><h2>误差对比 · '+metrics[key]+' / m/s</h2><p>'+first+' 至 '+last+' · 按绝对值从小到大</p>'+
    valid.map(x=>bar(x.name,x.m[key].toFixed(3),Math.abs(x.m[key])/max)).join('')+
    '</article><article><h2>同小时验证与当前采集</h2>'+opsTable(['来源','MAE','RMSE','偏差','本批时次'],list.map(x=>[x.name,
      ...Object.keys(metrics).map(k=>x.m?x.m[k].toFixed(3):'—'),pass(x.points===x.total,x.points+'/'+x.total)]))+
    '<p>100 米预报风速对照全部机组机舱风速小时均值，单位 m/s。偏差为预报减实测。高度与尾流影响会进入误差。未配对的历史来源留空。</p></article></div>'
  switches('weatherMetric',Object.entries(metrics),key)
  $('note').textContent='历史验证使用同一批完整小时 · 本批时次为当前气象采集状态'
}
function renderAdvice(){
  const a=data.advice,f=data.forecast
  const current=data.target>clock().slice(0,10)
  const title=opsHeading('日前算法推荐','MODEL SELECTION','<span>目标日 '+data.target+'</span>')
  $('note').textContent='相似日决策参考 · 未验证该选法能稳定优于固定模型 · 不自动切换'
  if(!a||!current||!f){
    $('workspace').innerHTML=title+'<article><h2>暂无推荐</h2><p>请等待完整的次日预报和至少 30 个历史参考日。</p></article>'
    return
  }
  const keys=Object.keys(liveNames),winner=a.mae[0]===a.mae[1]?null:keys[a.mae[0]<a.mae[1]?0:1]
  $('workspace').innerHTML=title+
    strip([['建议优先查看',winner?liveNames[winner]:'误差相同'],['相似日',a.days,'/ '+a.available+' 天'],['平均风速曲线距离',a.distance.toFixed(2),'m/s']])+
    '<div class="opsSplit"><article><h2>相似日历史表现</h2>'+
    opsTable(['算法','小时 MAE / MW','误差更低天数',''],keys.map((k,i)=>[liveNames[k],a.mae[i].toFixed(3),a.wins[i]+' / '+a.days,
      '<button class="jumpOps" data-pick="'+k+'">查看 ↗</button>']))+
    '<div class="explain">以 GFS 18Z 逐小时风速曲线的平均绝对差选出最相近的 30 天，在相同历史日比较两套模型的平均绝对功率误差。误差较小者优先。'+
    '<p>只使用起报日前的历史验证日。这里的 MAE 与首页按模型分歧分组的历史达标率含义不同。</p></div>'+
    (a.check?'<h2>历史滚动复核 · '+a.check.days+' 天</h2><p>同日小时 MAE · 越低越好</p>'+
      ['固定梯度树','固定样条','相似日推荐'].map((label,i)=>pair(label,a.check.mae[i].toFixed(3)+' MW')).join(''):'')+'</article>'+
    '<article><h2>目标日预测 · MW</h2>'+profile(keys.map((k,i)=>[liveNames[k],f.curves[k],colors[i],i===1]))+
    '<p>全天平均分歧 '+f.disagreement.toFixed(2)+' MW · 点击查看进入日前功率页。</p></article></div>'
}
function renderLogs(){
  const logs=data.operations||{collections:[],forecasts:[]},collection=opsState.log==='collection'
  const list=(collection?logs.collections:logs.forecasts).slice().reverse()
  $('workspace').innerHTML=opsHeading('自动运行记录','OPERATIONS LOG','<div class="switches"><div id="logKind"></div></div>')+
    '<div class="explain">'+(collection?'每次采集仅统计次日目标。时次含缓存复核，新增下载单列。':'记录生成结果与目标日。未生成表示当次无可用预测，记录从模块启用时开始。')+'</div>'+
    (!list.length?'<article>暂无记录</article>':collection?opsTable(['执行时间','有效 / 检查','新下载',...names],list.map(r=>[stamp(r.time),r.ok+' / '+r.checked,r.downloaded,...r.counts.map((n,i)=>pass(n===data.sources[i].expected,n+'/'+data.sources[i].expected))])):
    opsTable(['执行时间','目标日','预测状态'],list.map(r=>[stamp(r.time),r.target,pass(r.ready,r.ready?'已生成':'未生成')])))
  switches('logKind',[['collection','气象采集'],['forecast','日前预测']],opsState.log)
  $('note').textContent='最近 '+list.length+' 次记录 · 北京时间 · 未公开内部文件路径和原始日志'
}
function renderOperations(){
  document.body.dataset.tab='ops'
  $('ops').dataset.area=section
  $('badge').className='badge archive'
  $('badge').textContent=section==='logs'?'运行记录':section==='advice'?'辅助决策':'历史验证'
  $('foot').textContent='更新检查 '+local(data.checked)
  switches('sections',Object.entries(areas),section)
  const views={units:renderUnits,events:renderEvents,meteo:renderMeteo,advice:renderAdvice,logs:renderLogs}
  views[section]()
}
function setupOperations(){
  $('operations').onclick=()=>openArea(section||'units')
  $('sections').onclick=e=>{if(e.target.value)openArea(e.target.value)}
  $('workspace').onchange=e=>{
    if(e.target.id==='unitDate')return openArea('units',e.target.value)
    if(e.target.id==='eventMonth')opsState.month=e.target.value
    renderOperations()
  }
  $('workspace').onclick=e=>{
    const btn=e.target.closest('button')
    if(!btn)return
    if(btn.dataset.pick){primary=btn.dataset.pick;change('power');return}
    if(btn.dataset.unit!=null)opsState.unit=Number(btn.dataset.unit)
    const map={unitModels:'model',weatherMetric:'metric',logKind:'log'}
    if(map[btn.parentNode.id])opsState[map[btn.parentNode.id]]=btn.value
    renderOperations()
  }
  $('list').onclick=e=>{if(e.target.dataset.open)openArea(e.target.dataset.open)}
}
