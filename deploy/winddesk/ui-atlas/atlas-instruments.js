const micro=text=>'<small class="micro">'+text+'</small>'
function arcGauge(value,limit,unit){
  const pct=Math.round(100*value/limit)
  const label='占图表量程 '+limit+' '+unit+' 的 '+pct+'%'
  const arc='M 13 63 A 34 34 0 1 1 67 63'
  return '<svg viewBox="0 0 80 80" role="img" aria-label="'+label+'"><title>'+label+'</title>'+
    '<circle cx="40" cy="42" r="28" stroke="#384251" fill="none" stroke-dasharray="1 5"/>'+
    '<g fill="none" stroke-width="3"><path d="'+arc+'" stroke="#16181b"/>'+
    '<path d="'+arc+'" stroke="currentColor" pathLength="100" stroke-dasharray="'+pct+' 100"/></g>'+
    '<text x="40" y="46" font-size="11" text-anchor="middle">'+pct+'%</text></svg>'
}
function confidencePanel(c){
  if(!c||c.probability==null)return '<p>校准样本不足</p>'
  const pct=(c.probability*100).toFixed(1)
  return '<div class="confidence"><div class="row"><strong>'+pct+'<small>%</small></strong>'+
    '<span>达标　'+c.hits+' / '+c.days+' 天</span></div><div class="ruler"><div style="width:'+pct+
    '%"></div></div><p>10 分钟研究代理 · 分组尚不稳定，仅供参考</p></div>'
}

// The source supplies speed only. The pointer marks the peak hour on a 24 h clock.
function windClock(values){
  const peak=values.every(Number.isFinite)?Math.max(...values):-Infinity
  const h=values.indexOf(peak)
  const ticks=Array.from({length:96},(_,i)=>'<path transform="rotate('+i*3.75+' 100 100)" d="M100 19v'+(i%4?2:7)+'"/>').join('')
  const pointer=h<0?'':'<g transform="rotate('+h*15+' 100 100)"><path fill="#38BDF8" opacity=".2" d="M100 100L93 31H107Z"/>'+
    '<path d="M100 100V31" stroke="#38BDF8" stroke-width="2"/><path fill="#D4EFFF" d="M96 34L100 22L104 34Z"/></g>'
  return '<svg viewBox="0 0 200 200" role="img" aria-label="风速峰值时刻 '+(h<0?'缺测':hour(h))+'">'+
    '<g fill="none" stroke="#25303b"><circle cx="100" cy="100" r="83"/><circle cx="100" cy="100" r="30"/>'+
    '<path d="M100 12V188M12 100H188" stroke-dasharray="2 4"/>'+ticks+'</g>'+pointer+
    '<circle cx="100" cy="100" r="4" stroke="white" stroke-width="1.6" fill="black"/>'+
    '<g text-anchor="middle" fill="#78899C" font-size="10"><text x="100" y="13">00</text><text x="192" y="104">06</text>'+
    '<text x="100" y="195">12</text><text x="8" y="104">18</text></g></svg>'
}

// Fixed wind thresholds keep the same speed comparable across forecast dates.
const ramp=['#03070D','#0B2D4C','#185580','#C3EEFF']
function cellColor(t){
  const i=Math.min(2,Math.floor(t)),f=t-i
  return 'color-mix(in srgb, '+ramp[i]+' '+(100-f*100)+'%, '+ramp[i+1]+')'
}
const pair=(a,b)=>'<div class="pair"><span>'+a+'</span><b>'+b+'</b></div>'
const bar=(a,b,scale)=>'<div class="section">'+pair(a,b)+'<div class="ruler"><div style="width:'+Math.min(100,Math.max(0,scale*100))+'%"></div></div></div>'
function heatmap(rows,title,unit,help){
  const values=rows.flatMap(r=>r.values).filter(Number.isFinite)
  const wind=unit==='m/s'
  const top=Math.max(1,...values)
  const scale=wind?'10.5+':top.toFixed(1)
  let html='<div class="row"><h2>'+title+micro(wind?'7-SOURCE WIND MATRIX':'ABS ERROR')+'</h2><div class="legend">0<i></i>'+scale+' '+unit+'</div></div><div class="heat"><span></span>'
  for(let h=0;h<24;h+=3)html+='<span class="tick">'+pad(h)+'</span>'
  for(const row of rows){
    html+='<span>'+row.label+'</span>'
    row.values.forEach((v,h)=>{
      const t=!Number.isFinite(v)?null:!wind?3*v/top:v<4?v/4:v<7?1+(v-4)/3:2+Math.min(1,(v-7)/3.5)
      const color=t===null?'#10151d':cellColor(t)
      html+='<i data-h="'+h+'" data-info="'+row.label+'　'+hour(h)+'　'+(t===null?'缺测':v.toFixed(2)+' '+unit)+'" style="--cell:'+color+'"></i>'
    })
  }
  $('matrix').innerHTML=html+'</div><p id="read">'+help+'</p>'
  const grid=$('matrix').querySelector('.heat')
  grid.onpointermove=grid.onpointerdown=e=>{
    if(e.target.dataset.info){
      $('read').textContent=e.target.dataset.info
      if($('cursor')&&x){
        const pos=x(Number(e.target.dataset.h))
        $('cursor').innerHTML='<path stroke="#94A3B8" stroke-dasharray="4 3" d="M'+pos+' 8V'+(height-32)+'"/>'
      }
    }
  }
  grid.onpointerleave=()=>{$('read').textContent=help;if($('cursor'))$('cursor').replaceChildren()}
}
function instruments(){
  const {sources,forecast:f}=data
  const left=$('leftBottom'),right=$('rightBottom')
  const complete=sources.filter(s=>s.points.length===s.expected).length
  const n=sources.reduce((a,s)=>a+s.points.length,0),total=sources.reduce((a,s)=>a+s.expected,0)
  $('scope').innerHTML=past?'回放口径'+micro('VALIDATION'):'逐时风速'+micro('GFS 18Z / 100M')
  $('windDial').replaceChildren()
  $('siteInfo').innerHTML=pair('展示时长','24 h')+pair('曲线间隔','1 h')+
    (past?pair('评分间隔','10 min'):pair('预报高度','100 m'))+
    (past?pair('数据来源','历史验证'):'')+
    pair('实时 SCADA','未接入')
  if(past){
    const hist=cache[task][lead],dates=Object.keys(hist),i=dates.indexOf(day)
    const keys=Object.keys(hist[day].curves).filter(k=>algorithm==='all'||k===algorithm)
    const key=keys[0],label=tasks[task].models[key]
    const errors=d=>hist[d].curves[key].map((v,h)=>v-hist[d].actual[h])
    const visible=dates.slice(Math.max(0,i-6),i+1)
    heatmap(visible.map(d=>({label:d.slice(5),values:errors(d).map(Math.abs)})),label+' · 小时绝对误差','MW','截至目标日最近 '+visible.length+' 个完整日 · 点击色块查看误差')
    left.innerHTML='<h2>验证期日均准确率</h2><p>'+dates.length+' 个共同完整日 · 当前提前量</p>'
    for(const k of keys){
      const avg=mean(dates.map(d=>hist[d].scores[k]))
      left.innerHTML+=bar(tasks[task].models[k],avg.toFixed(2)+'%',avg/100)
    }
    const e=errors(day)
    right.innerHTML='<h2>分时段偏差</h2><p>'+label+' · 预测减实测</p>'
    for(let h=0;h<24;h+=6){
      const avg=mean(e.slice(h,h+6))
      right.innerHTML+=bar(pad(h)+' – '+pad(h+6)+' 时',(avg>=0?'+':'')+avg.toFixed(2)+' MW',Math.abs(avg)/Math.max(1,...e.map(Math.abs)))
    }
    return
  }
  const winds=sources.map((s,i)=>({label:names[i],values:Array.from({length:24},(_,h)=>value({...s,step:[3,6,6,1,3,3,6][i]},h))}))
  const speeds=winds[3].values,peakSpeed=speeds.every(Number.isFinite)?Math.max(...speeds):-Infinity
  $('scope').innerHTML='风速峰值 // 100M'+micro('GFS 18Z / PEAK HOUR')+
    '<span class="reading">'+(Number.isFinite(peakSpeed)?peakSpeed.toFixed(1)+' <small>m/s</small><em>'+hour(speeds.indexOf(peakSpeed))+' CST</em>':'—')+'</span>'
  $('windDial').innerHTML=windClock(speeds)
  heatmap(winds,'七源风速对照','m/s','100 米风速 · 中间时次线性插值，缺测留空 · 触摸查看数值')
  if(power){
    left.innerHTML='<div class="row"><h2>气象采集'+micro('NWP INGEST')+'</h2><span class="status '+(complete<7?'critical':'')+'">'+complete+' / 7 '+(complete===7?'NOMINAL':'PENDING')+'</span></div><p>'+n+' / '+total+' 时次 · 检查 '+local(data.checked)+'</p>'
    sources.forEach((s,i)=>{
      left.innerHTML+='<div class="mrow"><span class="feed '+(s.points.length<s.expected?'critical':'')+'">'+names[i]+'</span><small>'+ (s.received?s.received.slice(11,16):'待接收')+'</small><span class="status '+(s.points.length<s.expected?'critical':'')+'">'+s.points.length+'/'+s.expected+'</span></div>'
    })
    left.innerHTML+='<div class="pipeline">DATA PIPELINE <span class="'+(n===total?'':'warn')+'">'+(n===total?'SYNCED':'PENDING')+' · '+(total-n)+' MISSING</span></div>'
  }else{
    left.innerHTML='<h2>峰值风速</h2><p>目标日逐时峰值 · m/s</p>'
    for(const row of winds){
      const max=Math.max(...row.values.filter(Number.isFinite))
      left.innerHTML+='<div class="mrow"><span>'+row.label+'</span><small>'+
        (Number.isFinite(max)?hour(row.values.indexOf(max)):'—')+'</small><span>'+
        (Number.isFinite(max)?max.toFixed(2):'—')+'</span></div>'
    }
  }
  if(power&&f){
    const vs=f.curves[primary],gap=f.curves.LightGBM.map((v,i)=>Math.abs(v-f.curves.Spline[i]))
    const maxGap=Math.max(...gap)
    const sections=[0,6,12,18].map(h=>mean(vs.slice(h,h+6)))
    right.innerHTML='<h2>分时段平均功率'+micro('BLOCK PROFILE (MW)')+'</h2><p>'+(primary==='Spline'?'SPLINE':'GBDT')+'</p>'
    sections.forEach((v,i)=>{right.innerHTML+=bar(pad(i*6)+' – '+pad(i*6+6)+' CST',v.toFixed(2)+' <small>MW</small>',v/Math.max(1,...vs))})
    right.innerHTML+='<div class="detail"><h2>双模型分歧'+micro('DIVERGENCE')+'</h2>'+pair('平均',f.disagreement.toFixed(2)+' MW')+
      pair('最大','<small>@ '+hour(gap.indexOf(maxGap))+'</small> <span class="warn">'+maxGap.toFixed(2)+' MW</span>')+'</div>'
  }else{
    right.innerHTML='<h2>各源日均风速</h2><p>仅统计覆盖 24 小时的来源 · m/s</p>'
    for(const row of winds){
      const v=row.values.every(Number.isFinite)?mean(row.values):null
      right.innerHTML+=bar(row.label,v===null?'—':v.toFixed(2),(v||0)/Math.max(1,...winds.flatMap(r=>r.values)))
    }
  }
}
