let autoState,liveBusy=false
const safeLive=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const liveCard=(label,value,note)=>'<div><small>'+label+'</small><strong>'+value+'</strong><span>'+note+'</span></div>'
function startAuto(){
 const demo=config.demo
 $('auto').innerHTML=`<div class="row"><h1>${demo?'历史滚动模拟':'自动接入与预测'}</h1><button id="viewAuto">查看最新曲线 →</button></div>
 <div class="liveStats" id="jobCards"></div>
 <div class="panel"><h2>${demo?'模拟时钟 · 北京时间':'本机监测目录'}</h2>
 <p id="inbox"></p>
 <div class="flex" ${demo?'':'hidden'}><label>起点 <input id="cursor" type="datetime-local" step="900"></label>
 <label>每推进 15 分钟 <select id="speed">${[2,5,15,60].map(x=>'<option value="'+x+'">'+x+' 秒</option>').join('')}</select></label></div>
 <div class="flex"><label><input type="checkbox" id="auUltra"> 超短期 · 每刻钟</label><label><input type="checkbox" id="auDay"> 日前 · 次日预测</label>
 <label><input type="checkbox" id="au14"> R4 扩展模式（覆盖两项默认模型）</label><input type="time" aria-label="日前执行时间" id="auClock" max="08:59"><label><input type="checkbox" id="follow" checked> 驾驶舱跟随新批次</label></div>
 <div class="flex"><button class="primary" id="auStart">保存并启动</button><button id="auPause">暂停</button><button id="auRetry">立即重试</button><button id="auAck">确认告警</button></div>
 <p id="auInfo" role="status"></p></div><div class="panel"><h2>运行日志　<small>最近 80 条</small></h2><div id="auLog"></div></div>`
 $('viewAuto').onclick=async()=>{await refreshRegistry();await openRecord(autoState.last.id,true)}
 $('auStart').onclick=()=>pollLive({fusion:$('au14').checked,ultra:$('auUltra').checked,day:$('auDay').checked,clock:$('auClock').value,cursor:$('cursor').value.replace('T',' '),speed:+$('speed').value}).then(scheduleLive)
 for(const [id,key] of [['auPause','pause'],['auRetry','retry'],['auAck','ack']])$(id).onclick=()=>pollLive({[key]:true}).then(scheduleLive)
 $('liveFlag').onclick=()=>go('auto')
 pollLive().then(scheduleLive)
 document.addEventListener('visibilitychange',()=>{if(document.hidden)clearTimeout(liveTimer);else scheduleLive()})
}
let liveTimer=0
function scheduleLive(){
 clearTimeout(liveTimer)
 if(document.hidden||!$('auto'))return
 liveTimer=setTimeout(async()=>{await pollLive();scheduleLive()},autoState?.enabled?3000:10000)
}
async function pollLive(payload){
 if(liveBusy&&!payload)return
 liveBusy=true
 try{
 const s=await engineAPI('auto',payload),prev=autoState
 if(!prev){
  $('auClock').value=s.clock;$('speed').value=s.speed;$('cursor').value=s.cursor.replace(' ','T')
  $('au14').checked=s.fusion;$('auUltra').checked=s.ultra;$('auDay').checked=s.day
  $('inbox').textContent=s.demo?'在预装库中逐时计算，已存批次复用。预测只取起报前可用输入，实测曲线和考核用于事后复盘。':'将标准 SCADA 和 GFS CSV 放入此目录。每 5 秒扫描，两次稳定后增量导入。 '+s.folder
 }
 autoState=s
 if(payload?.pause||prev?.enabled&&!s.enabled)$('cursor').value=s.cursor.replace(' ','T')
 $('viewAuto').disabled=!s.last
 $('auStart').disabled=s.enabled
 $('auPause').disabled=!s.enabled
 for(const id of ['au14','auClock','auUltra','auDay','cursor','speed'])$(id).disabled=s.enabled
 $('jobCards').innerHTML=liveCard('任务状态',s.enabled?'运行中':'已暂停',s.demo?'历史回放':'本机时钟')+liveCard(s.demo?'下一起报':'北京时间',(s.demo?s.cursor:s.now).slice(11),(s.demo?s.cursor:s.now).slice(0,10))+liveCard('最近完成',s.last?'#'+s.last.id:'—',s.last?taskText(s.last.kind)+' '+s.last.when:'等待任务')+liveCard('预测待重试',Object.keys(s.pending).length,s.alarm?'有未确认告警':'无未确认告警')
 $('auLog').innerHTML=s.events.map(e=>'<div class="'+(e.error?'warnLive':'')+'"><time>'+e.at+'</time>'+safeLive(e.text)+'</div>').join('')||'等待首次运行'
 $('auInfo').textContent=s.enabled?'修改配置前请暂停。关闭程序后任务停止，重新启动沿用已保存状态。':'暂停期间不采集、不预测。'
 $('liveFlag').hidden=!s.alarm&&!s.enabled
 $('liveFlag').className=s.alarm?'warnLive':''
 $('liveFlag').textContent=(s.alarm?'⚠ '+s.alarm:s.demo?'模拟运行中 · 下一时刻 '+s.cursor:'自动采集运行中 · '+s.now)+'　·　查看任务'
 if(s.serial!==prev?.serial&&s.serial){
  await refreshRegistry()
  if(s.last&&(prev||s.enabled)&&$('follow').checked&&!running&&!$('modal').open&&['dashboard','forecast'].includes(document.body.dataset.page))await openRecord(s.last.id)
  if(document.body.dataset.page==='gx')loadGX()
 }
 }catch(e){$('auInfo').textContent=e.message;$('liveFlag').hidden=false;$('liveFlag').textContent='运行状态读取失败 · '+e.message}
 finally{liveBusy=false}
}
const gxNum=x=>x==null?'—':x.toFixed(2)
let gxSeq=0
async function loadGX(){
 if(!$('gxDate')){
 $('gx').innerHTML=`<div class="row"><h1>广西风电考核</h1><span>南方区域 · 2025 修订口径试算</span></div>
 <div class="panel"><div class="flex"><label>目标日 <input type="date" id="gxDate" value="${config.demo?'2024-10-01':registry.history[0]?.when.slice(0,10)||new Date(Date.now()+28800000).toISOString().slice(0,10)}"></label>
 <label>当月装机 MW <input type="number" id="gxCap" step=".01" min=".01" value="52.16"></label>
 <select id="gxMode"><option value="ultra">超短期 · 16 次均值</option><option value="day">日前 · 逐机求和</option></select><button class="primary" id="gxGo">重新计算</button></div>
 <details><summary>当日限电及豁免修正</summary><p>每行填时刻、英文逗号和可用功率 MW，如 08:15,32.5。获准豁免填 08:30,免。可按规定标记受限时段及随后一小时。仅用于当前日期试算，切换日期清空。</p><textarea id="gxMarks" rows="4" placeholder="08:15,32.5"></textarea></details>
 <p id="gxMsg"></p></div><div id="gxBody"></div>
 <div class="panel"><h2>计算依据与边界</h2>
 <p>日准确率 = 100% × [1 − √平均值((实测 − 预测)² / max(实测, 0.2 × 当月装机)²)]。默认用十台 SCADA 聚合代替关口计量，限电需补可用功率。相同起报取最后保存的版本，超短期每个目标需前 15 分钟至 4 小时的 16 次完整预测。</p>
 <p>日前 60%，超短期 65%。每差一个百分点向上取整，乘装机 × 0.2 小时 × 广西系数 2。日统计、月考核。月度上限 10 小时与中期及上报率共享。中期第 4 日门槛 40%，上报率 100%，本版没有相应预测或调度回执，两项未计入。缺点只显示参考分，不推算全天。</p>
 <p>按 2025 口径回算历史，未核实场站调度归属、后续参数调整和实际报送版本。仅供内部分析。<a target="_blank" rel="noopener" href="https://nfj.nea.gov.cn/xwzx/tzgg/202502/P020250214585645425665.pdf">南方能源监管局 · 风电细则及附表 1（联网查看）</a></p></div>`
 $('gxGo').onclick=loadGX
 $('gxDate').onchange=()=>{$('gxMarks').value='';loadGX()}
 $('gxMode').onchange=$('gxCap').onchange=loadGX
 $('gxMarks').oninput=()=>{$('gxMsg').textContent='修正待重新计算';$('gxBody').replaceChildren()}
 }
 const seq=++gxSeq
 try{
 const date=$('gxDate').value,task=$('gxMode').value,marks={}
 for(const line of $('gxMarks').value.trim().split('\n').filter(Boolean)){
  if(!/^([01]\d|2[0-3]):(00|15|30|45),(免|\d+(\.\d+)?)$/.test(line.trim()))throw Error('请按 08:15,32.5 或 08:30,免 填写')
  const [t,v]=line.trim().split(',');marks[t]=v==='免'?null:+v
 }
 $('gxMsg').textContent='正在汇总有效样本…'
 const data=await engineAPI('gx',{date,marks,cap:+$('gxCap').value})
 if(seq!==gxSeq)return
 const r=data.month.find(x=>x.date===date),item=r[task],points=item.points
 const card=(k,name,limit)=>{
  const x=r[k]
  return liveCard(name+' · 门槛 '+limit+'%',gxNum(x.score)+(x.n?'%':''),x.n+'/96 点 · '+(x.n<96?'样本不足':x.hours?'未达标':'达标'))
 }
 const tick=i=>String(Math.floor(i/4)).padStart(2,'0')+':'+String(i%4*15).padStart(2,'0')
 const max=Math.max(data.cap,...points.flatMap(x=>x.slice(0,2)))
 const line=(k,color)=>points.map((x,i)=>x[k]==null?'':'<circle cx="'+(30+i*10)+'" cy="'+(204-185*x[k]/max)+'" r="2.7" fill="'+color+'"><title>'+tick(i)+' · '+gxNum(x[k])+' MW</title></circle>'+(i&&points[i-1][k]!=null?'<path stroke="'+color+'" stroke-width="2" d="M'+(20+i*10)+' '+(204-185*points[i-1][k]/max)+'L'+(30+i*10)+' '+(204-185*x[k]/max)+'"/>':'')).join('')
 const score=x=>x.n?gxNum(x.score)+'%'+(x.n===96?'':' *'):'—'
 $('gxMsg').textContent='按本机已保存预测复盘 · '+(item.n===96?'当日样本齐全':'有效 '+item.n+' / 96 点，星号为部分样本参考值')+' · 不用于结算'
 $('gxBody').innerHTML='<div class="liveStats">'+card('ultra','超短期',65)+card('day','日前',60)+liveCard('所选任务 · 日考核 MWh',gxNum(item.mwh),item.n===96?'完整日试算':'暂不计算')+liveCard('月内已算项 · MWh',data.month.some(x=>x.day.n===96||x.ultra.n===96)?gxNum(data.limited):'—','两类完整日合计 · 共享封顶前 '+gxNum(data.hours)+' h')+'</div>'+
 '<div class="panel"><div class="row"><h2>'+taskText(task)+'功率 · MW</h2><b><span style="color:#09a18d">● 实测 / 修正</span>　<span style="color:#488bf4">● 预测</span></b></div><svg viewBox="0 0 1020 242" width="100%">'+[0,.5,1].map(v=>'<path d="M30 '+(204-v*185)+'h950" stroke="#94aabe" opacity=".35"/><text x="0" y="'+(201-v*185)+'" fill="currentColor">'+Math.round(max*v)+'</text>').join('')+line(0,'#09a18d')+line(1,'#488bf4')+[0,16,32,48,64,80,95].map(i=>'<text x="'+(12+i*10)+'" y="230" fill="currentColor">'+tick(i)+'</text>').join('')+'</svg><details><summary>逐点明细 · 96 点</summary>'+tableHTML(['时刻','实测 / 修正 MW','预测 MW','预测份数','差值 MW'],points.map(([a,p,n],i)=>[tick(i),gxNum(a),gxNum(p),n,a==null||p==null?'—':gxNum(p-a)]))+'</details></div>'+
 '<div class="panel"><h2>月内记录 · 点击日期切换</h2>'+tableHTML(['日期','超短期','有效点','日前','有效点','已算电量 MWh'],data.month.map(x=>['<button data-gx="'+x.date+'">'+x.date+'</button>',score(x.ultra),x.ultra.n,score(x.day),x.day.n,x.day.n===96||x.ultra.n===96?gxNum((x.day.mwh||0)+(x.ultra.mwh||0)):'—']))+'</div>'
 for(const b of $('gxBody').querySelectorAll('[data-gx]'))b.onclick=()=>{$('gxDate').value=b.dataset.gx;$('gxDate').onchange()}
 }catch(e){$('gxMsg').textContent=e.message;$('gxBody').replaceChildren()}
}
