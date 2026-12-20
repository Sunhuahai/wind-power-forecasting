// Keep imported observations separate from the immutable review archive.
(()=>{
 const host=$('importer')
 host.innerHTML='<div class="row"><h1>原始数据导入</h1><small>十机风电场　/　北京时间</small></div>'
 if(local){
  host.innerHTML+='<div class="panel">请双击「启动 WindDesk.cmd」后进入数据管理，启用 CSV 导入和特征处理。当前浏览器预览仅支持下方历史目录。</div>'
  return
 }
 host.innerHTML+=`<section class="panel importPanel">
 <div class="flex"><h2>①　导入 CSV</h2><button id="format" class="push">字段与示例说明</button></div>
 <p>选择风机 10 分钟 SCADA 和逐小时 GFS，可一次导入 10 台风机。支持分次追加，单个文件不超过 128 MiB。</p>
 <div class="flex"><input type="file" multiple accept=".csv" id="raw" aria-label="选择 SCADA 和 GFS 文件">
 <button class="primary" id="load" disabled>开始导入</button><button id="quality" hidden>导出质检报告</button></div>
 <p id="progress" role="status"></p><div id="reports"></div>
 <div class="flex"><b id="inventory">正在读取本机数据…</b><button class="push" id="refresh">刷新数据概览</button></div>
 <p id="met"></p><details id="stock"><summary>查看各机组时间范围与异常记录数</summary><div id="stockRows"></div></details></section>
 <section class="panel importPanel"><div class="flex"><h2>②　自动对齐与生成模型输入</h2><button id="sampleTime" class="push">填入示例时间</button></div>
 <p id="guide"></p>
 <div class="flex"><select id="kind" aria-label="任务"><option value="ultra">超短期 · 4 小时</option><option value="day">日前 · 24 小时</option></select>
 <label><span id="timeTitle"></span>　<input type="date" id="when"></label><input type="time" id="at" step="900" aria-label="起报时分">
 <button id="build" class="primary">生成特征</button></div>
 <div id="result" role="status"></div></section>`
 const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
 const request=async(path,data)=>{
  const response=await fetch('/api/'+path,data?{method:'POST',headers:{'Content-Type':data instanceof File?'application/octet-stream':'application/json'},body:data instanceof File?data:JSON.stringify(data)}:{})
  if(!response.ok)throw Error('本机请求失败 '+response.status)
  const obj=await response.json()
  if(obj.error)throw Error(obj.error)
  return obj
 }
 const n=x=>x.toLocaleString('zh-CN')
 const headings=['来源','原始行','入库新增','文件内重复','缺口点','异常行','负功率','说明']
 let report=[]
 async function refresh(){
  try{
   const {units,gfs,files}=await request('inventory')
   $('inventory').textContent='本机数据　'+files+' 个文件　·　SCADA '+units.length+' / 10 台　·　'+n(units.reduce((s,r)=>s+r[1],0))+' 行'
   $('met').textContent=gfs[0]?'GFS　'+n(gfs[0])+' 行　·　'+gfs[1]+' 个起报批次　·　有效时间 '+gfs[2]+' 至 '+gfs[3]:'尚未导入 GFS 数据'
   $('stockRows').innerHTML=tableHTML(['机组','入库行数','开始时间','结束时间','异常行'],ids.map(k=>units.find(r=>r[0]===k)||[k,'未导入','—','—','—']))
   $('stock').hidden=!units.length
  }catch{$('inventory').textContent='无法连接本机数据库，请检查启动窗口。'}
 }
 $('format').onclick=()=>modal('<h2>数据格式与样例</h2><p>首次使用请打开交付目录的「示例数据」，一次选中全部 11 个 CSV，导入后点击「填入示例时间」。样例取自项目原始记录，已去除场名和馈线。</p><p>SCADA 读取设备名称、型号名称、统计时间、平均网侧有功功率、风速、叶轮与发电机转速、三叶片桨距角及运行、故障、维护时长。列名与单位请参照样例，F11 允许缺少叶轮转速。</p><p>GFS 使用 issue_time_bj、valid_time_bj、lead_hour、u100、v100、t2m、sp、rh。温度 K、气压 Pa、湿度 %，时间为北京时间。</p><p>当前只支持项目格式的 UTF-8 或 GB18030 CSV。单文件独立提交，冲突不覆盖。负功率保留，缺口按文件内相邻记录计算。导入数据只存本机，与下方历史数据目录分开。</p>')
 function ready(){
  const count=$('raw').files.length
  $('load').disabled=!count
  $('progress').textContent=count?'已选择 '+count+' 个文件':'尚未选择 CSV 文件，请先选择 SCADA 或 GFS 文件后再点击“开始导入”。'
 }
 $('raw').onchange=ready
 $('refresh').onclick=refresh
 $('load').onclick=async()=>{
  const files=[...$('raw').files]
  report=[];$('reports').innerHTML='';$('result').innerHTML='';$('quality').hidden=true
  for(const k of ['load','raw','build','refresh'])$(k).disabled=true
  let failed=0
  try{
   for(const [j,f] of files.entries()){
    $('progress').textContent='正在处理 '+(j+1)+' / '+files.length+'　'+f.name
    try{
     if(!/\.csv$/i.test(f.name)||!f.size||f.size>128*1024**2)throw Error('请选择非空且不超过 128 MiB 的 CSV')
     const r=await request('ingest',f)
     report.push([r.source,r.rows,r.added,r.duplicates,r.gaps,r.bad,r.negative,
      (r.repeat?'已跳过重复文件':r.rotor?'F11 叶轮转速折算':r.cycles?r.cycles+' 批气象':'成功')])
    }catch(e){failed++;report.push([f.name,'—',0,'—','—','—','—','失败 · '+e.message])}
    $('reports').innerHTML=tableHTML(headings,report.map(r=>r.map(esc)))
   }
   $('progress').textContent='已处理 '+files.length+' 个文件，失败 '+failed+' 个。缺口与异常按单文件统计，负功率保留。'
   $('quality').hidden=false
   await refresh();await refreshRegistry()
  }finally{
   for(const k of ['load','raw','build','refresh'])$(k).disabled=false
  }
 }
 $('quality').onclick=()=>{
  const cell=v=>'"'+String(v).replace(/^[\s]*[=+@-]/,"'$&").replaceAll('"','""')+'"'
  download('WindDesk-quality.csv','\ufeff'+[headings,...report].map(r=>r.map(cell).join(',')).join('\r\n'))
 }
 function guide(){
  const ultra=$('kind').value==='ultra'
  $('at').hidden=!ultra
  $('timeTitle').textContent=ultra?'起报日期':'目标日'
  $('guide').textContent=ultra?'需要 10 台机组近 4 小时的完整记录，建议提供 6 小时。GFS 需同一批覆盖未来 4 小时。':'日前模型仅使用 GFS，需前一日 09:00 前起报，连续覆盖目标日零点至次日零点。'
  $('result').replaceChildren()
 }
 for(const k of ['kind','when','at'])$(k).onchange=guide
 $('sampleTime').onclick=()=>{$('when').value='2024-10-01';$('at').value='06:00';guide()}
 $('build').onclick=async()=>{
  const task=$('kind').value,ultra=task==='ultra',when=$('when').value+(ultra?' '+$('at').value:'')
  const out=$('result')
  if(!$('when').value||ultra&&!$('at').value){out.textContent='请先选择日期和时间。';return}
  out.textContent='正在核对批次、对齐时间并生成特征…'
  const locks=['build','load','raw','kind','when','at','sampleTime']
  locks.forEach(k=>$(k).disabled=true)
  try{
   const active=(typeof registry!=='undefined'?registry.packages.find(p=>p.active&&p.task===task):null)
   const {input,info,input_hash}=await request('features',{task,when,...(active?{hash:active.hash}:{})})
   const notes=[]
   if(info.held)notes.push('末端 5 分钟沿用最后观测，未取起报后的数据')
   if(info.median.length)notes.push(info.median.length+' 台按同档中位系数订正风速')
   if(info.shortContext)notes.push('辅助历史不足 6 小时，部分状态判断窗口缩短')
   if(info.flagged)notes.push(info.flagged+' 个机组时段有故障或维护标记')
   out.innerHTML='<h2>特征已生成　<span class="sub">'+(ultra?'10 × 298 列 + 集群 202 列':'96 行 × 10 列')+'</span></h2><p>选用 GFS 起报 '+info.gfs+'　·　目标 '+info.first+' 至 '+info.end+(ultra?'<br>SCADA 历史起点 '+info.start+'　·　最后观测 '+info.last:'')+(notes.length?'<br>'+notes.join('。'):'')+'</p><div class="flex"><button id="getInput">下载模型输入 JSON</button><button class="primary" id="tryRaw">浏览器试算</button><button id="saveForecast" class="primary">生成预测并保存</button></div>'
   $('getInput').onclick=()=>download(task+'-'+when.replace(/[: ]/g,'-')+'.json',JSON.stringify(input))
   $('saveForecast').onclick=()=>createRun(task,when,input_hash,active?.hash||'')
   $('tryRaw').onclick=()=>{
    mode(ultra)
    modal('<h2>导入数据试算 · '+versions[ultra]+'</h2><p>批次 '+when+'　/　GFS '+info.gfs+'　/　MW</p><div id="rawGraph"></div>')
    showBatch(input,$('rawGraph'))
   }
  }catch(e){out.textContent='未生成特征 · '+e.message}
  finally{locks.forEach(k=>$(k).disabled=false);$('load').disabled=!$('raw').files.length}
 }
 guide()
 ready()
 refresh()
})()

