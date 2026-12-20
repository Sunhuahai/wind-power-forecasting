function mountHistory(){
 const panel=document.createElement('section')
 panel.className='panel'
 panel.id='historyDemo'
 panel.innerHTML=`<div class="flex"><b>历史示例工作区　·　与正式库隔离</b><a class="push" href="examples.html" target="_blank" rel="noopener">数据范围与操作说明 ↗</a></div>
 <p id="demoNote" class="sub"></p><div class="flex" style="flex-wrap:wrap;gap:10px">
 <select id="demoTask" aria-label="示例任务"><option value="ultra">超短期 · 4 小时</option><option value="day">日前 · 24 小时</option></select>
 <select id="demoMonth" aria-label="月份"></select><select id="demoDate" aria-label="日期"></select><select id="demoTime" aria-label="起报时间"></select>
 <button id="demoRun" class="primary">按所选时间新建预测</button><button id="demoLatest">定位到最新</button></div>`
 $('workspace').prepend(panel)
 $('service').textContent='历史示例库 · 已连接'
 document.title='历史示例 | 风序 WindDesk'
 const task=$('demoTask'),month=$('demoMonth'),date=$('demoDate'),time=$('demoTime')
 const dates=()=>task.value==='day'?demoWindows.day:Object.keys(demoWindows.ultra)
 const set=(el,arr)=>el.replaceChildren(...arr.map(s=>new Option(s,s)))
 date.onchange=()=>{
  time.hidden=task.value==='day'
  set(time,demoWindows.ultra[date.value]||[])
 }
 month.onchange=()=>{
  set(date,dates().filter(d=>d.startsWith(month.value)))
  date.onchange()
 }
 task.onchange=()=>{
  set(month,[...new Set(dates().map(d=>d.slice(0,7)))])
  month.value='2024-10';month.onchange()
  if(!time.hidden)time.value='06:00'
  $('demoNote').textContent=(time.hidden?'360 个目标日 · 选择预测日期':'332 天共 28,863 个候选起报时刻 · 北京时间')+'　按初始数据覆盖筛选，点击新建并提交后查看保存批次。'
 }
 $('demoLatest').onclick=()=>{
  month.selectedIndex=month.length-1;month.onchange()
  date.selectedIndex=date.length-1;date.onchange()
  if(!time.hidden)time.selectedIndex=time.length-1
 }
 $('demoRun').onclick=()=>createRun(task.value,date.value+(time.hidden?'':' '+time.value))
 task.onchange()
 document.querySelector('#safety .sub').textContent='示例备份目录　%LOCALAPPDATA%\\WindDesk-Atlas-History\\backups'
}
