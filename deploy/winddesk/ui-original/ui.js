const $=id=>document.getElementById(id),fmt=(v,k=2)=>Number.isFinite(v)?v.toFixed(k):'—',opt=(k,v)=>'<option value="'+k+'">'+v+'</option>'
let u=true,view,active={true:boost},versions={true:'XGB-B',false:'ET-1'},candidate,modeNo=0
const names={direct:'XGBoost B · 整体',sum:'逐机求和',one:'XGBoost B · 单机',et:'ExtraTrees · 单机',v0:'V1 · 历史结果',v1:'V2 · 历史结果',v2:'V3 · 历史结果',v3:'V4 · 历史结果'}
const times=samples.cluster.times,dates=[...new Set(times.map(s=>s.slice(0,10)))]
$('target').innerHTML=opt('cluster','全场集群')+ids.map(t=>opt(t,t+' 号机组')).join('')
function hours(){
 const last=$('hour').value||'06:00'
 $('hour').innerHTML=times.filter(s=>s.startsWith($('date').value)).map(s=>opt(s.slice(11),s.slice(11))).join('')
 if([...$('hour').options].some(o=>o.value===last))$('hour').value=last
}
async function mode(flag){
 const seq=++modeNo
 try{
  if(flag)await ensureUltraInputs()
  else await ensureDayAssets()
 }catch(e){if(seq===modeNo)notice('资源加载失败：'+e.message);return}
 if(seq!==modeNo)return
 if(!active[flag]&&!savedRun)active[flag]=flag?boost:forest
 requestNo++;savedRun=null;sourceTagUpdate()
 const last=$('date').value
 u=flag
 $('us').className=u?'on':'';$('da').className=u?'':'on'
 $('dateLabel').textContent=u?'起报日期':'目标日'
 const list=u?dates:Object.keys(days).sort()
 $('date').innerHTML=list.map(s=>opt(s,s)).join('')
 if(list.includes(last))$('date').value=last
 $('hour').hidden=!u
 hours();methods()
}
function methods(){
 const group=$('target').value==='cluster'
 $('method').innerHTML=(savedRun&&!u&&group?['sum']:u?group?['direct','sum']:['one']:group?['sum','v0','v1','v2','v3']:['et']).map(k=>opt(k,names[k])).join('')
 render()
}
function render(){
 if(savedRun)return renderRecord()
 const t=$('target').value,d=$('date').value,h=$('hour').value,m=$('method').value,g=t==='cluster',i=times.indexOf(d+' '+h)
 document.getElementById("summaryText").textContent=u?'整点起报回放　·　未来 16 个时段':'日前回放　·　全天 96 个时段'
 const unit=u?1000:1,pack=active[u]||(u?boost:forest),arch=m.startsWith('v')
 const rows=ids.map(k=>u?predict(k,i,pack):ahead(k,d,pack))
 const a=u?samples[t].a[i].map(x=>x==null?null:x/1000):g?total(Object.values(days[d].a)):days[d].a[t]
 const sum=total(rows)
 const p=arch?days[d].v[+m[1]]:m==='direct'?predict(t,i,pack):g?sum:rows[ids.indexOf(t)]
 const c=g?u?m==='direct'?sum:predict(t,i,pack):arch?sum:days[d].v[3]:u?Array(16).fill(samples[t].prev[i]==null?null:samples[t].prev[i]/unit):null
 const compare=g?u?m==='direct'?'逐机求和':'整体预测':arch?'逐机求和':'V4 回测':'持续法'
 $('cmpLabel').hidden=!c;$('cmp').textContent=compare
 const b=$('compare').checked?c:null,show=$('actual').checked
 const start=Date.parse(d+'T'+(u?h:'00:00')+':00Z')
 const stamps=p.map((_,j)=>new Date(start+(j+Number(u))*900000).toISOString().slice(0,16).replace('T',' '))
 const version=arch?m.toUpperCase().replace(/\d/,String(+m[1]+1)):versions[u]
 drawView({p,a,b,stamps,t,d,h,m,version,compare,rows,show,g,arch})
}
function drawView(data){
 const {p,a,b,stamps,t,d,h,m,version,compare,rows,show,g,arch}=data
 const s=stats(p,a),peak=Math.max(...p)
 view=data
 $('heading').textContent=(g?'全场集群':t)+'功率曲线'
 $('range').textContent=stamps[0].slice(5)+' — '+stamps.at(-1).slice(5)+'　/　MW'
 $('numbers').innerHTML=[['首点预测 · '+stamps[0].slice(11),fmt(p[0]),'MW'],['预测峰值 · '+stamps[p.indexOf(peak)].slice(11),fmt(peak),'MW'],['预测电量',fmt(p.reduce((v,x)=>v+x,0)/4),'MWh'],['平均绝对误差 · '+s.n+'/'+p.length+' 点',show?fmt(s.mae):'已隐藏',show?'MW':'']].map(([l,v,z],j)=>'<div><small>'+l+'</small><b class="'+(j===0?'blue':'')+'">'+v+' <small>'+z+'</small></b></div>').join('')
 $('note').textContent=savedRun?recordNote(s): (arch?'归档回测':'本机推理')+' · '+version+'　'+(u?'整点回放，首点为起报后 15 分钟。'+(g?'整体模型上限 51.27 MW，逐机合计上限 52.16 MW。':'持续法沿用最近完整时段实测。'):'GFS 起报 '+days[d].issue+'，前一日 09:00 截止。'+(arch?'机组卡片仍使用单机模型。':'日前单机为新增试验基线。'))+(b&&show?'　对照 MAE '+fmt(stats(b,a).mae)+' MW':'')
 chart(p,show?a:null,b,stamps,compare)
 $('cardLabel').textContent='点击查看单机　·　'+stamps[0].slice(5)+' 首点预测 / '+(savedRun?version:versions[u])
 $('fleet').innerHTML=ids.map((k,j)=>'<button data-id="'+k+'" class="'+(t===k?'on':'')+'"><b>'+k+'</b> <span> / '+fmt(cap(k))+' MW</span><svg viewBox="0 0 60 90" fill="currentColor"><path d="M29 34L27 85H33L31 34M29 29Q22 21 30 0L31 29M33 32Q45 31 58 49L32 35M27 35Q23 46 2 49L26 32"/><circle cx="30" cy="32" r="4"/></svg><strong>'+fmt(rows[j][0])+' <small>MW</small></strong><span>峰值 '+fmt(Math.max(...rows[j]))+' MW</span></button>').join('')
}
function chart(p,a,b,stamps,cmp){
 const W=1200,H=260,L=54,R=1168,T=19,B=225,all=[...p,...(a||[]),...(b||[])].filter(Number.isFinite)
 const step=Math.max(.1,Math.ceil(Math.max(...all)*1.06/4*(Math.max(...all)>8?1:10))/(Math.max(...all)>8?1:10))
 const lo=Math.min(0,Math.floor(Math.min(...all)/step)*step),hi=step*4
 const X=i=>L+(R-L)*i/(p.length-1),Y=v=>B-(v-lo)/(hi-lo)*(B-T)
 let svg='<svg viewBox="0 0 1200 260" font-size="13" fill="#63768d"><defs><linearGradient id="fade" x2="0" y2="1"><stop stop-color="#297aff" stop-opacity=".16"/><stop offset="1" stop-color="#297aff" stop-opacity=".01"/></linearGradient></defs>'
 for(let j=0;j<=5;j++){
  const v=lo+(hi-lo)*j/5,y=Y(v)
  svg+='<path stroke="#e4ecf4" d="M54 '+y+'H1168"/><text x="42" y="'+(y+4)+'" text-anchor="end">'+Number(v.toFixed(2))+'</text>'
 }
 stamps.forEach((s,i)=>{if(i%(u?2:12)===0||i===p.length-1)svg+='<text x="'+X(i)+'" y="249" text-anchor="middle">'+s.slice(11)+'</text>'})
 function line(row,color,dash,fill){
  if(!row)return
  const path=row.map((v,i)=>v==null?'':(row[i-1]==null?'M':'L')+X(i)+' '+Y(v)).join('')
  if(fill)svg+='<path fill="url(#fade)" d="'+path+'L1168 '+B+'H54Z"/>'
  svg+='<path fill="none" stroke-linejoin="round" stroke="'+color+'" stroke-width="2.8" stroke-dasharray="'+dash+'" d="'+path+'"/>'
  if(u)row.forEach((v,i)=>{if(v!=null)svg+='<circle cx="'+X(i)+'" cy="'+Y(v)+'" r="3.6" stroke="white" fill="'+color+'"/>'})
 }
 line(p,'#256bea','none',true);line(b,'#d68b20','7 5');line(a,'#009c8b','none')
 $('chart').innerHTML=svg+'<path id="cross" stroke="#8098b0" stroke-dasharray="4 3"/></svg><div id="tip" hidden></div>'
 const el=$('chart'),tip=$('tip')
 el.onpointermove=e=>{
  const r=el.firstChild.getBoundingClientRect(),j=Math.max(0,Math.min(p.length-1,Math.round(((e.clientX-r.left)/r.width*W-L)/(R-L)*(p.length-1))))
  $('cross').setAttribute('d','M'+X(j)+' 12V225')
  tip.hidden=false;tip.style.left=(X(j)*r.width/W+(j>p.length*.6?-190:12))+'px'
  tip.innerHTML=stamps[j]+'<br>预测　'+fmt(p[j],3)+' MW'+(a?'<br>实测　'+fmt(a[j],3)+' MW':'')+(b?'<br>'+cmp+'　'+fmt(b[j],3)+' MW':'')
 }
 el.onpointerleave=()=>{tip.hidden=true;$('cross').removeAttribute('d')}
}
$('fleet').onclick=e=>{const k=e.target.closest('button')?.dataset.id;if(k){$('target').value=k;methods()}}
$('back').onclick=()=>{$('target').value='cluster';methods()}
$('us').onclick=()=>switchTask(true);$('da').onclick=()=>switchTask(false)
$('target').onchange=methods;$('date').onchange=()=>{hours();render()}
for(const k of ['hour','method','compare','actual'])$(k).onchange=render
function modal(html){$('body').innerHTML=html;$('modal').showModal()}
function table(){
 const {a,p,b,stamps,compare}=view
 return [['目标时刻','预测 MW','实测 MW','偏差 MW',...(b?[compare+' MW']:[])],...stamps.map((v,i)=>[v,fmt(p[i],5),fmt(a[i],5),fmt(a[i]==null?null:p[i]-a[i],5),...(b?[fmt(b[i],5)]:[])])]
}
$('detail').onclick=()=>modal('<h2>逐点明细</h2><p>偏差为预测减实测，缺测显示 —</p><table>'+table().map((r,i)=>'<tr>'+r.map(v=>i?'<td>'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')+'</table>')
function download(name,str){
 const link=document.createElement('a');link.download=name;link.href=URL.createObjectURL(new Blob([str]));link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
}
$('export').onclick=()=>{
 if(savedRun)return exportRecord()
 const {t,d,h,m,version}=view
 download(t+'_'+d+'_'+(u?h.replace(':',''):'DA')+'_'+version+'.csv','\ufeff'+table().map((r,i)=>[...r,...(i?[t,names[m],version,u?d+' '+h:days[d].issue,u?'超短期':'日前',versions[u]]:['对象','方案','版本','起报或GFS批次_BJT','任务','当前计算包'])].join(',')).join('\r\n'))
}
$('help').onclick=()=>modal('<h2>建议用这三步评审</h2><p>已入库预测请在“本机预测记录”中查看。一键预测根据本机数据范围推荐时间，并使用默认模型。自选时间与模型可指定起报时间。两者都会把结果保存到本机。批次对比可按时间和模型版本筛选，选择最多四个同任务批次，导出 Excel。以下步骤适用于内置历史回放。</p><p>① 从 10 月 1 日 06:00 开始，勾选逐机求和。看整体预测与逐机之和在出力下降时的差异。实测只用于事后核对。</p><p>② 点击 F01，查看 16 个时点。切到日前，查看目标日 00:00 至 23:45 的 96 点。返回集群可选四版历史结果。</p><p>③ 进入模型管理，点击对应任务的“导入与对比”，导出当前包，按同一结构导入新版本，先比较误差再试用。刷新页面恢复出厂模型。</p><h2>读图说明</h2><p>曲线为网侧实际功率任务，未生成可用功率、置信区间或设备告警。保留负实测，缺测断线。误差只计有实测的点，预测电量按各点功率 × 0.25 小时求和。隐藏实测只影响主图与误差展示，明细和 CSV 保留实测。</p><p>样本为历史数据，日期范围受 GFS 和实测覆盖限制。日前单机采用独立训练的试验模型。整体超短期与逐机求和的容量口径有差异，详见使用说明。</p>')
function score(pack){
 let values=[],actual=[]
 if(u){
  for(let i=0;i<times.length;i+=12){
   values.push(...predict('cluster',i,pack))
   actual.push(...samples.cluster.a[i].map(v=>v==null?null:v/1000))
  }
 }else for(const [d,g] of Object.entries(days)){
  values.push(...total(ids.map(t=>ahead(t,d,pack))));actual.push(...total(Object.values(g.a)))
 }
 const s=stats(values,actual)
 return s.n+' 点　MAE '+fmt(s.mae,3)+'　RMSE '+fmt(s.rmse,3)+' MW'
}
$('models').onclick=()=>{
 candidate=null
 const schema=u?'wind-ultra-B-1':'wind-day-ET-1'
 modal('<h2>模型管理 · '+(u?'超短期':'日前')+'</h2><p>当前版本　<b>'+versions[u]+'</b>　'+(u?'11 组 XGBoost，每组 16 个时效':'10 组 ExtraTrees，按机组求和')+'</p><p>模型结构　'+schema+'　/　仅支持同特征顺序的 JSON 包</p><div class="flex"><button id="save">导出当前包</button><button id="reset">恢复内置版</button></div><h2>离线试用</h2><p>选择可信的候选包，最大 24 MiB。检查结构后会比较'+(u?'集群整体模型，每隔 12 个起报样本抽取一批':'全部 73 个目标日的逐机汇总')+'。结果仅供筛选，单机仍需分别验收。</p><input type="file" id="file" accept=".json"><p id="status" style="white-space:pre-line"></p><button class="primary" id="apply" disabled>试用候选版</button><p class="sub">试用仅在本页生效，刷新后恢复内置模型。历史结果不随换模改变。</p>')
 $('save').onclick=()=>download(versions[u]+'.json',JSON.stringify({schema,version:versions[u],models:active[u]}))
 function change(pack,v){active[u]=pack;versions[u]=v;$('modal').close();methods()}
 $('reset').onclick=()=>change(u?boost:forest,u?'XGB-B':'ET-1')
 $('file').onchange=async e=>{
  $('apply').disabled=true
  const f=e.target.files[0]
  if(!f)return
  try{
   if(f.size>24*1024*1024)throw Error('文件过大')
   const obj=JSON.parse(await f.text())
   if(!document.contains(e.target)||e.target.files[0]!==f)return
   if(obj.schema!==schema||!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$/.test(obj.version)||typeof obj.version!=='string')throw Error('任务或版本号不匹配')
   if(obj.version===versions[u]||['XGB-B','ET-1','V1','V2','V3','V4'].includes(obj.version))throw Error('请为候选包设置独立 version，例如 test-02')
   validate(obj.models,u)
   $('status').textContent='当前　'+score(active[u])+'\n候选 '+obj.version+'　'+score(obj.models)
   candidate=obj;$('apply').disabled=false
  }catch(err){$('status').textContent='未启用 · '+err.message}
 }
 $('apply').onclick=()=>change(candidate.models,candidate.version)
}




