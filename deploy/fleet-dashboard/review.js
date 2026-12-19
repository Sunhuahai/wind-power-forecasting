// All models use the same complete validation days at the selected lead.
const review={month:'',dates:[],slot:1,pinned:false}
const scoreLabel=s=>s<60&&s.toFixed(2)==='60.00'?'<60.00':s.toFixed(2)
function metrics(rows,key){
  const errors=rows.flatMap(r=>r.curves[key].map((v,h)=>v-r.actual[h]))
  return {
    score:mean(rows.map(r=>r.scores[key])),
    hits:rows.filter(r=>r.scores[key]>=60).length,
    mae:mean(errors.map(Math.abs)),
    rmse:Math.sqrt(mean(errors.map(e=>e*e))),
    bias:mean(errors)
  }
}
function renderReview(history,dates,keys,models,horizon){
  const months=[...new Set(dates.map(d=>d.slice(0,7)))]
  if(!months.includes(review.month))review.month=months.at(-1)
  switches('months',months.map(m=>[m,m]),review.month)
  const available=dates.filter(d=>d.startsWith(review.month))
  const rows=available.map(d=>history[d])
  const [year,month]=review.month.split('-').map(Number)
  const count=new Date(year,month,0).getDate()
  const offset=(new Date(year,month-1,1).getDay()+6)%7
  const color=k=>colors[Object.keys(models).indexOf(k)]
  const label=k=>'<span class="modelName" style="--ink:'+color(k)+'">'+models[k]+'</span>'
  $('coverage').textContent=available.length+' / '+count+' 共同完整日'
  $('summary').innerHTML='<table><thead><tr><th>'+tasks[task].title+' · '+horizon+'</th><th>日均准确率</th><th>达标天数</th><th>达标率</th><th>小时 MAE</th><th>小时 RMSE</th><th>小时偏差</th></tr></thead><tbody>'+
    keys.map(k=>{
      const m=metrics(rows,k)
      return '<tr><th>'+label(k)+'</th><td>'+m.score.toFixed(2)+'%</td><td>'+m.hits+' / '+rows.length+
        '</td><td>'+(100*m.hits/rows.length).toFixed(1)+'%</td>'+
        [m.mae,m.rmse,m.bias].map(v=>'<td>'+v.toFixed(2)+' <small>MW</small></td>').join('')+'</tr>'
    }).join('')+'</tbody></table>'

  if(!review.dates.length||review.dates.some(d=>!history[d])){
    const last=available.at(-1)
    review.dates=[dates[dates.indexOf(last)-1]||dates[1]||last,last]
    review.slot=1
  }
  let cells=[...'一二三四五六日'].map(d=>'<small>'+d+'</small>').join('')+'<i></i>'.repeat(offset)
  for(let n=1;n<=count;n++){
    const d=review.month+'-'+pad(n),r=history[d],index=review.dates.indexOf(d)
    if(!r){cells+='<button disabled title="无共同完整数据">'+pad(n)+'</button>';continue}
    const values=keys.map(k=>models[k]+' '+scoreLabel(r.scores[k])+'%').join(' · ')
    const marks=keys.map(k=>'<i class="'+(r.scores[k]>=60?'hit':'miss')+'"></i>').join('')
    cells+='<button value="'+d+'" title="'+values+'" aria-label="'+d+' '+values+'" aria-pressed="'+(index>=0)+'">'+
      pad(n)+(index<0?'':'<b>'+'AB'[index]+'</b>')+'<span>'+marks+'</span></button>'
  }
  $('calendar').innerHTML=cells
  $('calKey').innerHTML=keys.map(label).join('')+'<small>按上方顺序读点 · 暗色日期无完整数据</small>'
  const powerValues=review.dates.flatMap(d=>[...history[d].actual,...keys.flatMap(k=>history[d].curves[k])])
  const ceiling=Math.ceil(Math.max(1,...powerValues)/5)*5
  const floor=Math.floor(Math.min(0,...powerValues))
  $('comparison').innerHTML=review.dates.map((d,i)=>{
    const row=history[d]
    const lines=[{name:'实测',values:row.actual,color:'#fff'},...keys.map(k=>({name:models[k],values:row.curves[k],color:color(k)}))]
    const traces=lines.map(line=>'<polyline fill="none" stroke="'+line.color+'" stroke-width="1.8" vector-effect="non-scaling-stroke" points="'+
      line.values.map((v,h)=>(h*500/23)+','+(ceiling-v)*100/(ceiling-floor)).join(' ')+'"><title>'+line.name+'</title></polyline>').join('')
    return '<section><div class="row"><button class="slot" data-slot="'+i+'" aria-pressed="'+(review.slot===i)+'">'+
      'AB'[i]+'　'+d+'</button><small>实测电量 '+(mean(row.actual)*24).toFixed(1)+' MWh</small>'+
      '<button class="openDay" data-date="'+d+'">回放 ↗</button></div>'+
      '<div class="miniChart"><small>'+ceiling+'</small><small>'+floor+'</small><svg viewBox="0 0 500 100" preserveAspectRatio="none" role="img" aria-label="'+d+' 逐小时功率">'+traces+'</svg></div>'+
      '<div class="timeAxis"><small>00</small><small>06</small><small>12</small><small>18</small><small>23</small></div>'+
      keys.map(k=>'<div class="daily">'+label(k)+'<b>'+scoreLabel(row.scores[k])+'%</b><span>MAE '+metrics([row],k).mae.toFixed(2)+' MW</span></div>').join('')+'</section>'
  }).join('')
  $('note').textContent='十分钟研究代理 · 日准确率 ≥ 60% 记为达标 · 仅比较同任务、同提前量的共同完整日'
  $('foot').textContent='白线为实测 · 偏差 = 预测 − 实测'
  $('csv').onclick=()=>exportReview(history,available,keys,models,horizon)
}
function exportReview(history,dates,keys,models,horizon){
  const table=[['验证日期','任务','提前量','算法','日准确率(%)','达标(≥60%)','小时MAE(MW)','小时RMSE(MW)','小时偏差(MW)','实测电量(MWh)','预测电量(MWh)']]
  for(const d of dates)for(const k of keys){
    const row=history[d],m=metrics([row],k)
    table.push([d,tasks[task].title,horizon,models[k],m.score,m.hits,...[m.mae,m.rmse,m.bias,
      24*mean(row.actual),24*mean(row.curves[k])].map(v=>v.toFixed(3))])
  }
  const file=new Blob(['\ufeff'+table.map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'})
  const link=document.createElement('a')
  link.href=URL.createObjectURL(file)
  link.download='WindAtlas-验证集-'+task+'-'+lead+'-'+review.month+'.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
function setupReview(){
  $('months').onclick=e=>{
    if(!e.target.value)return
    review.month=e.target.value
    const valid=Object.keys(cache[task][lead]).filter(d=>d.startsWith(review.month))
    if(review.pinned)review.dates[review.slot]=valid.find(d=>d!==review.dates[1-review.slot])||valid[0]
    else review.dates=[]
    render()
  }
  $('calendar').onclick=e=>{
    const d=e.target.closest('button')?.value
    if(!d)return
    review.pinned=true
    if(review.dates.includes(d))review.slot=review.dates.indexOf(d)
    else review.dates[review.slot]=d
    render()
  }
  $('comparison').onclick=e=>{
    if(e.target.dataset.date){
      day=e.target.dataset.date
      change('past')
    }else if(e.target.dataset.slot){
      review.pinned=true
      review.slot=Number(e.target.dataset.slot)
      render()
    }
  }
}
