// Local engine and immutable forecast records. Browser replay stays independent.
let savedRun=null,registry={packages:[],history:[]},requestNo=0,registryNo=0
const taskText=t=>t==='ultra'?'超短期':'日前'
async function engineAPI(action,data){
 const res=await fetch('/api/'+action,data?{method:'POST',headers:{'Content-Type':'application/json'},body:typeof data==='string'?data:JSON.stringify(data)}:{cache:'no-store'})
 if(!res.ok)throw Error('本地服务返回 '+res.status)
 const obj=await res.json()
 if(obj.error)throw Error(obj.error)
 return obj
}
function notice(text=''){
 $('alert').hidden=!text;$('alert').textContent=text
}
async function refreshRegistry(){
 const seq=++registryNo
 try{
  const next=await engineAPI('registry')
  if(seq!==registryNo)return registry
  registry=next
 }catch(e){if(seq!==registryNo)return registry;throw e}
 quickHint()
 $('recordsPick').innerHTML=registry.history.map(r=>opt(r.id,'#'+r.id+'　'+taskText(r.task)+'　'+r.when+'　/　'+r.version)).join('')
 $('source').options[1].disabled=!registry.history.length
 if(savedRun)$('recordsPick').value=savedRun.id
}
function sourceTagUpdate(){
 const isSaved=!!savedRun
 $('source').value=isSaved?'saved':'old'
 $('recordsPick').hidden=$('trace').hidden=!isSaved
 $('archiveDate').hidden=isSaved
 $('hour').hidden=isSaved||!u
 $('batch').hidden=isSaved
 $('excel').hidden=!isSaved
 $('sourceTag').textContent=['dashboard','forecast','units'].includes(document.body.dataset.page)?
   isSaved?'本机预测 · #'+savedRun.id:'历史回放':'离线工作台'
 for(const [button,task] of [['us','ultra'],['da','day']]){
  $(button).disabled=isSaved&&!registry.history.some(r=>r.task===task)
  $(button).title=$(button).disabled?'该任务尚无预测记录，请新建预测':''
 }
}
function switchTask(ultra){
 if(!savedRun)return mode(ultra)
 if(u===ultra)return
 const last=registry.history.find(r=>r.task===(ultra?'ultra':'day'))
 if(last)openRecord(last.id)
}
async function openRecord(id,home=false){
 const seq=++requestNo
 try{
  const record=await engineAPI('result',{id:Number(id)})
  if(seq!==requestNo)return
  savedRun=record;u=record.task==='ultra'
  $('us').className=u?'on':'';$('da').className=u?'':'on'
  $('recordsPick').value=record.id
  if(home)$('target').value='cluster'
  sourceTagUpdate();methods();notice()
  if(home)go('dashboard')
 }catch(e){
  if(seq!==requestNo)return
  sourceTagUpdate();notice('无法读取批次：'+e.message)
 }
}
function renderRecord(){
 const {series,actuals,stamps,manifest,when}=savedRun
 const t=$('target').value,m=$('method').value,g=t==='cluster',rows=ids.map(k=>series[k])
 const p=g?series[m==='direct'?'cluster':'sum']:series[t],a=actuals[t]
 const c=g&&u?series[m==='direct'?'sum':'cluster']:null
 const compare=m==='direct'?'逐机求和':'整体预测'
 $('cmpLabel').hidden=!c;$('cmp').textContent=compare
 $('summaryText').textContent=taskText(savedRun.task)+'　·　'+when+'　/　'+manifest.version
 drawView({p,a,b:$('compare').checked?c:null,stamps,t,d:when.slice(0,10),h:when.slice(11),
           m,version:manifest.version,compare,rows,show:$('actual').checked,g,arch:false})
}
function recordNote(s){
 const r=savedRun
 return '批次 #'+r.id+'　·　'+r.manifest.version+'　·　GFS '+r.info.gfs+'　·　'+
  (s.n?'实测匹配 '+s.n+'/'+r.stamps.length+' 点':'暂无对应实测，暂不计算误差')+
  (u?'　·　整体模型上限 51.27 MW，逐机合计上限 52.16 MW。':'　·　日前为单机试验模型求和。')
}
function exportRecord(){
 const r=savedRun
 const fields=['批次','对象','方案','任务','基准时间或目标日','GFS起报_BJT','版本','模型SHA256','输入SHA256']
 const values=[r.id,view.t,names[view.m],taskText(r.task),r.when,r.info.gfs,r.manifest.version,r.model_hash,r.input_hash]
 download('WindDesk-'+r.id+'-'+view.t+'.csv','\ufeff'+table().map((row,j)=>[...row,...(j?values:fields)].join(',')).join('\r\n'))
}
function traceRecord(){
 const r=savedRun
 const msg=[r.info.lead!=null?'GFS 起始时效 '+r.info.lead+' 小时':'',
  r.info.wxFilled?.length?'同批气象插值 '+r.info.wxFilled.join('、'):'',
  Object.keys(r.info.holds||{}).length?'SCADA 沿用前值 '+Object.keys(r.info.holds).join('、'):'',
  r.info.suspects?.length?'疑似限电 '+r.info.suspects.join('、'):'',
  r.info.faults?.length?'故障 '+r.info.faults.join('、'):'',
  r.info.maintenance?.length?'维护 '+r.info.maintenance.join('、'):'',
  r.info.held?'末端 5 分钟沿用上一观测':'',r.info.shortContext?'辅助历史不足 6 小时':'',
  r.info.median.length?'风速使用同档中位系数的机组 '+r.info.median.join('、'):'',
  r.info.flagged?'故障或维护标记 '+r.info.flagged+' 个机组时段':''].filter(Boolean).join('。')
 modal('<h2>预测批次 #'+r.id+'</h2><p>'+taskText(r.task)+'　'+r.when+'　/　'+r.manifest.algorithm+'　'+r.manifest.version+'</p>'+
  '<p>保存时间 '+r.created+'（北京时间）<br>GFS 起报 '+r.info.gfs+'<br>目标时段 '+r.stamps[0]+' 至 '+r.stamps.at(-1)+
  (r.info.last?'<br>SCADA 最后观测 '+r.info.last:'')+'</p><p>'+msg+'</p><p class="digest">模型 SHA-256　'+r.model_hash+'<br>输入 SHA-256　'+r.input_hash+
  '</p><p>保留原始预测，实测从本机数据按目标时刻匹配。仅供评审。</p><div class="flex"><button id="snapshot">下载输入快照</button><button id="allCSV" class="primary">导出全场与单机 CSV</button></div>')
 $('snapshot').onclick=async()=>{
  try{
   const response=await fetch('/api/snapshot',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:r.id})})
   const raw=await response.text()
   if(!response.ok||!JSON.parse(raw).schema)throw Error('读取快照失败')
   download('input-'+r.id+'.json',raw)
  }catch(e){$('snapshot').textContent='下载失败，请检查服务后重试'}
 }
 $('allCSV').onclick=()=>{
  const keys=[...ids,...(u?['cluster']:[]),'sum']
  const cols=['批次','任务','版本','基准时间或目标日','GFS起报_BJT','目标_BJT',...keys.map(k=>k==='sum'?'逐机求和_MW':k==='cluster'?'集群整体_MW':k+'_MW')]
  const rows=r.stamps.map((s,j)=>[r.id,taskText(r.task),r.manifest.version,r.when,r.info.gfs,s,...keys.map(k=>fmt(r.series[k][j],6))])
  download('forecast-'+r.id+'.csv','\ufeff'+[cols,...rows].map(row=>row.join(',')).join('\r\n'))
 }
}
async function createRun(task,when='',hash,previewHash=''){
 try{await refreshRegistry()}catch(e){notice(e.message);return}
 modal(`<h2>新建本机预测</h2><p>从已导入的 SCADA 和 GFS 生成模型输入，计算并保存所有机组及集群结果。</p>
 <div class="runForm">
 <label>任务<select id="newTask"><option value="ultra">超短期 · 16 点</option><option value="day">日前 · 96 点</option></select></label>
 <label><span id="whenLabel">起报日期</span><input id="newDate" type="date"></label>
 <label id="newTimeRow">起报时刻<input id="newTime" type="time" step="900"></label>
 <label>独立引擎模型<select id="newPack"></select></label></div>
 <p id="runMsg" role="status"></p><div class="flex"><button id="goInput">前往数据管理</button><button id="submitRun" class="primary">计算并保存到驾驶舱</button></div>`)
 const isUltra=()=>$('newTask').value==='ultra'
 function fields(){
  $('newTimeRow').hidden=!isUltra()
  $('whenLabel').textContent=isUltra()?'起报日期':'目标日'
  const packages=registry.packages.filter(m=>m.task===$('newTask').value)
  $('newPack').innerHTML=packages.map(m=>opt(m.hash,m.version+(m.active?' · 默认':''))).join('')
  $('newPack').value=packages.find(m=>m.active).hash
 }
 $('newTask').value=task;$('newDate').value=when.slice(0,10);$('newTime').value=when.slice(11)
 if(hash)for(const k of ['newTask','newDate','newTime'])$(k).disabled=true
 $('newTask').onchange=fields;fields()
 $('goInput').onclick=()=>{$('modal').close();go('data')}
 const btn=$('submitRun'),msg=$('runMsg')
 btn.onclick=async()=>{
  const date=$('newDate').value,time=$('newTime').value
  if(!date||isUltra()&&!time){msg.textContent='请填写完整的预测时间。';return}
  const taskName=$('newTask').value,whenValue=date+(isUltra()?' '+time:''),selectedHash=$('newPack').value
  btn.disabled=true;msg.textContent='正在校验输入并运行本地模型…'
  try{
   let expected=hash
   if(hash&&selectedHash!==(previewHash||'')){
    const fresh=await engineAPI('features',{task:taskName,when:whenValue,hash:selectedHash})
    expected=fresh.input_hash
   }
   const req={task:taskName,when:whenValue,hash:selectedHash,input_hash:expected}
   const saved=await executeRun(req,msg)
   await refreshRegistry()
   if(!btn.isConnected||!$('modal').open){notice('批次 #'+saved.id+' 已保存，可从本机预测记录打开。');return}
   $('modal').close();await openRecord(saved.id,true)
   if(saved.repeat&&savedRun?.id===saved.id)notice('相同输入与模型已保存，已打开原批次 #'+saved.id+'。')
  }catch(e){msg.textContent='未完成 · '+e.message}
  finally{btn.disabled=false}
 }
}
function drawRegistry(){
 const el=$('registry')
 el.hidden=false
 el.innerHTML='<h2>独立预测引擎</h2><p>默认版本只影响新建预测。切换至原版本即可回滚，已保存的预测保留当时的数值。</p>'+
 tableHTML(['任务','版本','来源','SHA-256 前 12 位','状态','管理'],registry.packages.map(m=>[
 taskText(m.task),m.version,m.builtin?'内置':'导入',m.hash.slice(0,12),m.active?'默认':'可选',
 '<button data-download="'+m.hash+'">导出包</button> '+(m.active?'':'<button data-use="'+m.hash+'">设为默认</button>')]))+
 '<label>登记可信模型包　<input id="register" type="file" accept=".wdmodel"></label><p id="regMsg" role="status">只接收相同特征协议的标准包，最大 24 MiB。校验值不能证明包的来源。</p>'
 $('register').onchange=async e=>{
  const f=e.target.files[0]
  if(!f)return
  try{
   if(f.size>24*1024*1024)throw Error('超过大小限制')
   $('regMsg').textContent='正在校验模型清单和权重…'
   const obj=await f.text()
   const result=await engineAPI('register',obj)
   await refreshRegistry();drawRegistry()
   $('regMsg').textContent=result.version+(result.repeat?' 已登记，未重复写入':' 通过结构校验，可在新建预测中选择')
  }catch(e){$('regMsg').textContent='登记失败 · '+e.message}
 }
 el.onclick=async e=>{
  const {use,download:key}=e.target.dataset
  try{
   if(use){registry.packages=await engineAPI('activate',{hash:use});quickHint();drawRegistry()}
   if(key){
    // Download exact bytes to preserve the canonical float representation.
    const res=await fetch('/api/package',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({hash:key})})
    if(!res.ok)throw Error('读取模型包失败')
    const txt=await res.text(),m=JSON.parse(txt)
    if(m.error)throw Error(m.error)
    download(m.manifest.version+'.wdmodel',txt)
   }
  }catch(e){$('regMsg').textContent=e.message}
 }
}
async function startRecords(){
 await refreshRegistry()
 $('runBar').hidden=false
 $('actionBar').hidden=false
 $('quickTask').value=config.prefs.task;quickHint()
 $('newRun').onclick=()=>createRun(u?'ultra':'day')
 $('trace').onclick=traceRecord
 $('recordsPick').onchange=()=>openRecord($('recordsPick').value)
 $('source').onchange=async()=>{
  if($('source').value==='saved')openRecord(registry.history[0].id)
  else{requestNo++;await mode(u);notice()}
 }
 $('reloadRuns').onclick=async()=>{
  try{await refreshRegistry();if(savedRun)await openRecord(savedRun.id);else notice('本机已保存 '+registry.history.length+' 个批次。')}
  catch(e){notice(e.message)}
 }
 if(registry.history.length)await openRecord(registry.history[0].id)
}


