// Schematic only. Geometry and blade motion do not encode turbine telemetry.
function landscape(){
  let terrain='',machines='',particles=''
  // Schematic light points follow the contours without encoding real positions.
  for(let i=0;i<1250;i++){
    const x=i*137.507%360
    const y=100+Math.sin(x/42)*12+Math.cos(x/23)*7+(i*59.047%100)
    const r=(i%13===0?1.04:.48)
    particles+='<circle cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="'+r+'" opacity="'+(.18+(i%7)*.09).toFixed(2)+'"/>'
  }
  for(let i=0;i<31;i++){
    let line=''
    for(let x=0;x<=360;x+=4){
      const y=111+i*3.8+9*Math.sin(x/45+i/4)+6*Math.cos(x/19-i/6)+7*Math.sin(x/74+i/3)
      line+=(x?'L':'M')+x+' '+y.toFixed(1)
    }
    terrain+='<path d="'+line+'" stroke="#20baff" opacity="'+(.15+.23*Math.sin(Math.PI*i/30))+'" stroke-width=".7" fill="none"/>'
  }
  const silhouettes=[[54,140,.55],[277,156,.78],[151,172,1.15]]
  silhouettes.forEach(([x,y,k],i)=>{
    machines+='<g transform="translate('+x+' '+y+') scale('+k+')"><ellipse rx="22" ry="6" fill="#16bafa26" stroke="#4feaff"/><ellipse rx="12" ry="3" fill="#3dcbff"/><path d="M-3 0L-1.2-83H1.2L3 0Z" fill="url(#tower)"/><g transform="translate(0 -83) rotate('+i*31+')"><g class="rotor"><use href="#blade"/><use href="#blade" transform="rotate(120)"/><use href="#blade" transform="rotate(240)"/></g><circle r="3.6" fill="#eafcff" stroke="#47d6ff"/></g></g>'
  })
  return '<svg viewBox="0 0 360 205" aria-hidden="true"><defs><linearGradient id="tower"><stop stop-color="#fff"/><stop offset=".5" stop-color="#8cdeff"/><stop offset="1" stop-color="#177aef"/></linearGradient><path id="blade" d="M-1 0L-3-13Q-1-48 1-59Q3-58 2-10L1 0Z" fill="url(#tower)"/></defs><g stroke="#2378b5" stroke-width=".6" fill="none"><circle cx="151" cy="77" r="72" stroke-dasharray="1 4"/><circle cx="151" cy="77" r="63" stroke-dasharray="65 15 4 8"/><path d="M0 77H360M151 0V190" stroke-dasharray="3 5"/></g>'+terrain+'<g fill="#60daff" class="dust">'+particles+'</g>'+machines+'</svg>'
}
function dial(c){
  if(!c||c.probability===null)return '<p>校准样本不足</p>'
  const pct=(c.probability*100).toFixed(1)
  return '<div class="confidence"><strong>预测可信度 · 历史达标率</strong><div class="meter"><svg viewBox="0 0 128 128" aria-hidden="true"><circle cx="64" cy="64" r="60" fill="none" stroke="#488bb3" stroke-width="4" stroke-dasharray="1 5.28"/><circle cx="64" cy="64" r="50" fill="#082744" stroke="#184973" stroke-width="8"/><circle cx="64" cy="64" r="50" fill="none" stroke="#48efff" stroke-width="8" pathLength="100" stroke-dasharray="'+pct+' 100" transform="rotate(-90 64 64)"/><text x="64" y="72" fill="#abfaff" font-size="24" font-weight="600" text-anchor="middle">'+pct+'%</text></svg><div><small>相似分歧样本</small><b>'+c.days+'</b> 天<small>日准确率 ≥ 60%</small><b>'+c.hits+'</b> 天</div></div><small>10 分钟研究代理 · 分组效果尚不稳定，仅供参考</small></div>'
}
const pair=(a,b)=>'<div class="pair"><span>'+a+'</span><b>'+b+'</b></div>'
const bar=(a,b,scale)=>'<div class="section">'+pair(a,b)+'<div class="ruler"><div style="width:'+Math.min(100,Math.max(0,scale*100))+'%"></div></div></div>'
function heatmap(rows,title,unit,help){
  const values=rows.flatMap(r=>r.values).filter(Number.isFinite)
  const top=Math.max(1,...values)
  let html='<div class="row"><h2>'+title+'</h2><div class="legend">0<i></i>'+top.toFixed(1)+' '+unit+'</div></div><div class="heat"><span></span>'
  for(let h=0;h<24;h+=3)html+='<span class="tick">'+pad(h)+'</span>'
  for(const row of rows){
    html+='<span>'+row.label+'</span>'
    row.values.forEach((v,h)=>{
      const t=Number.isFinite(v)?v/top:null
      const color=t===null?'#142a40':'hsl('+(220-38*t)+' 85% '+(17+39*t)+'%)'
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
        $('cursor').innerHTML='<path stroke="#7decff" stroke-dasharray="4 3" d="M'+pos+' 8V'+(height-32)+'"/>'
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
  const sums=(a,b)=>'<div><b>'+a+'</b><small>'+b+'</small></div>'
  const base='<div class="sums">'+sums('24','展示时长 / h')+sums('1','曲线间隔 / h')+sums('100','预报高度 / m')+'</div>'
  $('siteInfo').innerHTML=base+'<div class="detail">'+pair('数据口径',past?'历史验证':power?'气象驱动试算':'数值天气预报')+pair('风机示意','未接入实时 SCADA')+'</div>'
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
  heatmap(winds,'七源风速对照','m/s','100 米风速 · 中间时次线性插值，缺测留空 · 触摸查看数值')
  if(power){
    left.innerHTML='<div class="row"><h2>气象采集</h2><span class="status '+(complete<7?'warn':'')+'">'+complete+' / 7</span></div><p>'+n+' / '+total+' 时次 · 检查 '+local(data.checked)+'</p>'
    sources.forEach((s,i)=>{
      left.innerHTML+='<div class="mrow"><span>'+names[i]+'</span><small>'+ (s.received?local(s.received):'待接收')+'</small><span class="status '+(s.points.length<s.expected?'warn':'')+'">'+s.points.length+'/'+s.expected+'</span></div>'
    })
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
    right.innerHTML='<h2>分时段平均功率</h2><p>'+liveNames[primary]+' · MW</p>'
    sections.forEach((v,i)=>{right.innerHTML+=bar(pad(i*6)+' – '+pad(i*6+6)+' 时',v.toFixed(2),v/Math.max(1,...sections))})
    right.innerHTML+='<div class="detail">'+pair('双模型平均分歧',f.disagreement.toFixed(2)+' MW')+pair('最大分歧 '+hour(gap.indexOf(maxGap)),maxGap.toFixed(2)+' MW')+'</div>'
  }else{
    right.innerHTML='<h2>各源日均风速</h2><p>仅统计覆盖 24 小时的来源 · m/s</p>'
    for(const row of winds){
      const v=row.values.every(Number.isFinite)?mean(row.values):null
      right.innerHTML+=bar(row.label,v===null?'—':v.toFixed(2),(v||0)/Math.max(1,...winds.flatMap(r=>r.values)))
    }
  }
}
