const pages={
 dashboard:['综合驾驶舱','M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z'],
 forecast:['功率预测','M3 4v16h18 M5 15l5-6 4 4 7-9'],
 analysis:['批次对比','M3 3v18h18 M7 17l5-7 4 3 5-8 M7 8l4-3 5 3 5-5'],
 auto:['自动运行','M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2M12 6v6l4 3'],
 stage15:['双目标验证','M3 20V4m0 16h18M5 16l5-8 5 5 6-10M6 7l5 7 4-3 6 6'],
 month14:['整月验证','M4 5h16v16H4z M8 2v6m8-6v6M4 10h16m-12 5 3 3 5-5'],
 lab:['模型评估','M3 21V4m0 17h18M6 15l5-6 4 3 6-8'],
 gx:['广西考核','M3 20h18M5 16V9m7 7V4m7 12v-6'],
 units:['风机管理','M12 11L10 22h4z M12 10L10 2Q15 5 12 10L21 13Q16 15 12 10L3 14Q5 9 12 10'],
 data:['数据管理','M3 6C3 1 21 1 21 6S3 11 3 6V18C3 23 21 23 21 18V6 M3 12C3 17 21 17 21 12'],
 models:['模型管理','M2 7L12 2L22 7L12 12Z M2 12L12 17L22 12 M2 17L12 22L22 17'],
 settings:['系统设置','M3 6h5m5 0h8M3 17h10m5 0h3 M8 6a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0 M13 17a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0']
}
const local=location.protocol==='file:',defaults={task:'ultra',theme:'light',compare:false}
let config,catalog=null
const columns=['日期','超短期起报批次','日前 GFS 起报','日前集群有效实测点']
const tableHTML=(labels,rows)=>'<div class="scroll"><table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
function ensureCatalog(){
 if(catalog)return catalog
 if(typeof days==='undefined')throw Error('日前数据尚未加载')
 catalog=[...new Set([...dates,...Object.keys(days)])].sort().map(day=>{
  const slots=times.filter(t=>t.startsWith(day)),g=days[day]
  const n=g?total(ids.map(t=>g.a[t])).filter(Number.isFinite).length:null
  return {day,slots,n,issue:g?.issue}
 })
 $('month').innerHTML=opt('','全部月份')+[...new Set(catalog.map(r=>r.day.slice(0,7)))].map(s=>opt(s,s)).join('')
 return catalog
}
function records(){
 ensureCatalog()
 const a=$('archiveFrom').value,b=$('archiveTo').value
 return catalog.filter(r=>(!a||r.day>=a)&&(!b||r.day<=b)&&r.day.startsWith($('month').value)&&(!$('missing').checked||r.n!=null&&r.n<96))
}
function showData(){
 const rows=records()
 $('coverage').textContent='超短期 '+times.length+' 个整点批次　 /　日前 '+Object.keys(days).length+' 个目标日，其中 '+catalog.filter(r=>r.n===96).length+' 天实测完整。仅列出内置历史数据。'
 $('records').innerHTML=rows.length?tableHTML([...columns,'打开回放'],rows.map(r=>[r.day,r.slots.length,r.issue||'—',r.n==null?'无日前样本':r.n+' / 96',
 (r.slots.length?'<button data-slot="'+r.slots[0]+'">超短期</button> ':'')+(r.issue?'<button data-day="'+r.day+'">日前</button>':'')])):'没有符合条件的日期'
 $('catalog').disabled=!rows.length
}
$('catalog').onclick=()=>download('WindDesk-catalog.csv','\ufeff'+[columns,...records().map(r=>[r.day,r.slots.length,r.issue,r.n])].map(r=>r.join(',')).join('\r\n'))
$('archiveFrom').onchange=$('archiveTo').onchange=$('month').onchange=$('missing').onchange=showData
$('records').onclick=async e=>{
 const {slot,day}=e.target.dataset
 if(!slot&&!day)return
 $('target').value='cluster';await mode(!!slot)
 $('date').value=day||slot.slice(0,10);hours()
 if(slot)$('hour').value=slot.slice(11)
 render();go('forecast')
}
function showUnits(){
 const matches=ids.filter(t=>t.includes($('query').value.trim().toUpperCase())&&(!$('rating').value||cap(t)===Number($('rating').value)))
 $('unitList').innerHTML='<p>'+matches.length+' 台　·　合计 '+fmt(matches.reduce((s,t)=>s+cap(t),0))+' MW　·　'+view.stamps[0]+' 首点　·　'+(savedRun?savedRun.manifest.version+' · 批次 #'+savedRun.id:versions[u])+'</p>'+
 (matches.length?tableHTML(['机号','型号','额定 MW','预测 MW','实测 MW','单机曲线'],matches.map(t=>{
 const v=savedRun?savedRun.actuals[t][0]:u?samples[t].a[times.indexOf(view.d+' '+view.h)][0]:days[view.d].a[t][0]
 return ['<b>'+t+'</b>','GW191/'+config.turbines[t],fmt(cap(t)),fmt(view.rows[ids.indexOf(t)][0]),fmt(v==null?null:v/(!savedRun&&u?1000:1)),'<button data-unit="'+t+'">查看预测 →</button>']
 })):'没有匹配的机组')
}
$('query').oninput=$('rating').onchange=showUnits
$('unitList').onclick=e=>{if(e.target.dataset.unit){$('target').value=e.target.dataset.unit;methods();go('forecast')}}
function showModels(){
 if(!local)drawRegistry()
 $('modelList').innerHTML='<h2>浏览器回放与临时试用</h2><p>此处不改变独立引擎版本。当前任务为'+(u?'超短期':'日前')+'。试用版本仅对本页生效，刷新恢复内置模型。</p>'+tableHTML(['任务','当前版本','模型','预测对象','输出','管理'],[true,false].map(flag=>[
 flag?'超短期':'日前',versions[flag],flag?'XGBoost B':'ExtraTrees','10 台单机'+(flag?' + 集群整体':'求和'),flag?'16 点':'96 点','<button data-pack="'+flag+'">导入与对比</button>'
 ]))+'<h2>历史对照</h2><p>日前 V1 至 V4 为归档结果，供集群回放对照。日前单机模型是试验基线。</p><p>超短期整体模型保留原有 51.27 MW 限幅。台账装机合计 52.16 MW，现场使用前需核实。</p>'
}
$('modelList').onclick=async e=>{if(e.target.dataset.pack){await mode(e.target.dataset.pack==='true');showModels();$('models').click()}}
$('modal').addEventListener('close',()=>{if(document.body.dataset.page==='models')showModels()})
function route(){
 const k=config.access.features.includes(location.hash.slice(1))?location.hash.slice(1):'dashboard'
 document.body.dataset.page=k
 if(!running&&k!=='dashboard'&&k!=='forecast')$('progressBox').hidden=true
 $('title').textContent=pages[k][0]
 document.title=pages[k][0]+' · 风序 WindDesk'
 for(const a of $('nav').children)a.classList.toggle('selected',a.hash==='#'+k)
 $('workspace').hidden=!['dashboard','forecast'].includes(k)
 for(const id of ['units','data','library','settings','analysis','auto','gx','lab','month14','stage15'])$(id).hidden=k!==(id==='library'?'models':id)
 if(k==='dashboard'){
  $('target').value='cluster';$('actual').checked=true;methods()
  if(!local&&autoState?.enabled&&autoState.last&&$('follow').checked&&savedRun?.id!==autoState.last.id)openRecord(autoState.last.id)
 }
 const lazy={
  stage15:[['results15.js','validate15.js'],()=>validation15()],
  month14:[['nov14.js','month.js'],()=>monthReview()],
  lab:[['year13.js','lab.js'],()=>showLab()],
  data:[['day-data.js'],()=>showData()],
 }
 if(lazy[k]){
  const [scripts,run]=lazy[k]
  ensureScripts(scripts).then(()=>{if(document.body.dataset.page===k)run()}).catch(e=>{if(document.body.dataset.page===k)notice(e.message)})
 }else if(k==='gx')loadGX()
 else if(k==='analysis')openAnalysis()
 else if(k==='units')showUnits()
 else if(k==='models')showModels()
 sourceTagUpdate()
 if(k==='settings'){
  $('theme').value=config.prefs.theme;$('task').value=config.prefs.task;$('overlay').checked=config.prefs.compare;$('saved').textContent=''
 }
 window.scrollTo(0,0)
}
function go(k){if(location.hash==='#'+k)route();else location.hash=k}
$('jump').onclick=()=>go('forecast')
$('allUnits').onclick=()=>go('units')
$('fleet').addEventListener('click',e=>{if(e.target.closest('[data-id]'))go('forecast')})
$('commit').onclick=async()=>{
 const prefs={task:$('task').value,theme:$('theme').value,compare:$('overlay').checked}
 try{
  if(local)localStorage.setItem('winddesk-v02',JSON.stringify(prefs))
  else{
   const res=await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(prefs)})
   if(!res.ok)throw Error('写入失败')
   await res.text()
  }
  config.prefs=prefs;document.body.dataset.theme=prefs.theme;$('compare').checked=prefs.compare;render()
  $('saved').textContent='已保存。默认任务在下次启动时生效。'
 }catch{$('saved').textContent='保存失败，请检查本地服务或浏览器存储权限。'}
}
async function boot(){
 if(local){
  let prefs
  try{prefs=JSON.parse(localStorage.getItem('winddesk-v02'))}catch{}
  config={prefs:prefs||defaults,turbines:Object.fromEntries(ids.map(t=>[t,Math.round(cap(t)*1000)])),access:{features:Object.keys(pages)}}
 }else config=await (await fetch('/api/workspace')).json()
 if(Object.keys(config.turbines).length!==ids.length||ids.some(t=>Math.abs(config.turbines[t]/1000-cap(t))>1e-6||!config.turbines[t]))throw Error('台账与模型不一致')
 $('service').textContent=local?'离线预览 · 浏览器':'本地服务 · 已连接'
 $('system').textContent=local?'独立预览模式。设置保存在当前浏览器，使用启动脚本可连接本机数据库。':'Python 本地服务已连接，设置、机组台账及导入的观测与气象数据保存在本机 SQLite 数据库中。'
 document.body.dataset.theme=config.prefs.theme
 $('compare').checked=config.prefs.compare
 await mode(config.prefs.task==='ultra')
 $('nav').innerHTML=config.access.features.map(k=>'<a href="#'+k+'"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+pages[k][1]+'"/></svg>'+pages[k][0]+'</a>').join('')
 if(!local)await startRecords()
 if(config.demo)mountHistory()
 if(!local)startAuto()
 window.onhashchange=route;route()
}
boot().catch(e=>{$('alert').hidden=false;$('alert').textContent='初始化失败，请重新启动本地服务。'+e.message;$('service').textContent='初始化失败'})


