;(() => {
  const pane = document.getElementById('atlas')
  const el = id => document.getElementById('at'+id)
  const labels = {
    day:{V38:'多源时序融合',V6:'集合风场融合'},
    ultra:{V7:'空间风场网络',V2:'历史功率融合'},
    medium:{V33:'分时效加权融合',V40:'时序注意力融合',V2:'GFS 固定融合'}
  }
  const colors=['#2878ee','#0eac96','#ed9639','#8292aa']
  const sum = row => row.reduce((a,b)=>a+b,0)
  const opt = (key,text) => '<option value="'+key+'">'+text+'</option>'
  const stat = (label,value) => '<div><small>'+label+'</small><b>'+value+'</b></div>'
  let output, records, replayTask, currentLead, columns, serial=0
  async function call(params){
    const response=await fetch('/api/atlas',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(params)})
    if(!response.ok)throw Error('本地服务不可用')
    const result=await response.json()
    if(result.error)throw Error(result.error)
    return result
  }
  async function load(params){
    const id=++serial
    el('Error').textContent='正在读取…'
    el('Result').hidden=true
    try {
      const data=await call(params)
      if(id!==serial)return
      if(params.action==='replay'){
        records=data
        replayTask=params.task
        currentLead=params.lead
        el('Date').innerHTML=Object.keys(data).reverse().map(d=>opt(d,d)).join('')
      }else{
        const list=await call({action:'list'})
        if(id!==serial)return
        output=data.output||data
        el('History').innerHTML=list.map(r=>opt(r.id,'#'+r.id+' · '+r.target+' · '+r.created.slice(5,16).replace('T',' '))).join('')
        el('History').value=data.id||params.id
      }
      el('Error').textContent=''
      render()
    }catch(e){
      if(id===serial)el('Error').textContent=e.message
    }
  }
  function chart(title,series,stats,note){
    const keys=Object.keys(series)
    const max=Math.max(5,Math.ceil(Math.max(...Object.values(series).flat())/5)*5)
    const x=i=>48+i*920/23, y=v=>234-v*214/max
    let svg=''
    for(let i=0;i<=5;i++){
      const v=i*max/5
      svg+='<path stroke="var(--line)" d="M48 '+y(v)+'H968"/><text x="37" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>'
    }
    for(let i=0;i<24;i+=2)svg+='<text text-anchor="middle" x="'+x(i)+'" y="257">'+String(i).padStart(2,'0')+':00</text>'
    keys.forEach((k,j)=>{
      svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2.5" points="'+series[k].map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'
    })
    columns=[['北京时间',...keys],...Array.from({length:24},(_,i)=>[String(i).padStart(2,'0')+':00',...keys.map(k=>series[k][i])])]
    el('Result').innerHTML='<div class="atGrid">'+stats+'</div><div class="atRow"><strong>'+title+' · MW</strong>'+
      keys.map((k,j)=>'<span class="atKey" style="color:'+colors[j]+'">━ '+k+'</span>').join('')+
      '<button id="atExport">导出逐小时 CSV</button></div><svg viewBox="0 0 1000 270" role="img" aria-label="逐小时功率曲线">'+svg+
      '</svg><div class="atNote" id="atRead"></div><p>'+note+'</p>'
    const read=i=>el('Read').textContent=columns[i+1][0]+'　'+keys.map(k=>k+' '+series[k][i].toFixed(2)+' MW').join('　·　')
    el('Result').querySelector('svg').onpointermove=e=>{
      const box=e.currentTarget.getBoundingClientRect()
      read(Math.max(0,Math.min(23,Math.round(((e.clientX-box.left)/box.width*1000-48)*23/920))))
    }
    read(0)
    el('Export').onclick=()=>{
      const a=document.createElement('a')
      a.href=URL.createObjectURL(new Blob(['\ufeff'+columns.map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}))
      a.download='风迹-'+title+'.csv'
      a.click()
      setTimeout(()=>URL.revokeObjectURL(a.href),1000)
    }
    el('Result').hidden=false
  }
  function render(){
    if(el('Mode').value==='replay'){
      const d=el('Date').value, row=records?.[d]
      if(!row)return
      const names=labels[replayTask], lines={}
      let stats=''
      for(const [key,label] of Object.entries(names)){
        const values=row.curves[key]
        lines[label]=values
        stats+=stat(label+' · 小时 MAE', (sum(values.map((v,i)=>Math.abs(v-row.actual[i])))/24).toFixed(2)+' MW')
      }
      lines['实测']=row.actual
      const horizon=replayTask==='ultra'?'提前 '+currentLead+' 分钟':(replayTask==='day'?'日前 ':'中期 ')+'D+'+currentLead
      chart(d+' '+horizon,lines,stats,'验证集回放 · '+Object.keys(records).length+' 个共同完整日。十机合计按小时展示，仅比较本组算法。这里展示已计算的历史结果。')
      return
    }
    if(!output)return
    const key=el('Model').value, other=key==='LightGBM'?'Spline':'LightGBM'
    const a=output.forecasts[key], b=output.forecasts[other], c=a.confidence
    const advice=output.advice
    const choice=advice&&advice.mae[0]!==advice.mae[1]?(advice.mae[0]<advice.mae[1]?'风速梯度树':'风速样条曲线'):'暂无偏好'
    const stats=stat('预计电量',sum(a.power).toFixed(2)+' MWh')+stat('峰值功率',Math.max(...a.power).toFixed(2)+' MW')+
      stat('历史达标频率 · '+c.hits+'/'+c.days,c.probability==null?'样本不足':(100*c.probability).toFixed(1)+'%')+
      stat('双模型分歧',output.disagreement_mw.toFixed(2)+' MW')
    chart(output.target_day+' '+(output.example?'示例试算':'日前试算'),{[a.name]:a.power,[b.name]:b.power},stats,
      'GFS 18Z · 北京时间接收 '+output.received_at.slice(0,16).replace('T',' ')+' · 十机合计，原生 24 个小时均值。历史达标频率采用 10 分钟研究代理口径，不代表正式考核或本次正确概率。'+
      (advice?'<br>相似日建议 · '+choice+'　最近似的 30 天小时 MAE，梯度树 '+advice.mae[0]+' MW，样条 '+advice.mae[1]+' MW。仅供参考，未自动切换。':''))
  }
  function replay(){
    load({action:'replay',task:el('Task').value,lead:Number(el('Lead').value)})
  }
  function task(){
    const t=el('Task').value, n=t==='medium'?7:t==='ultra'?24:1
    el('Lead').innerHTML=Array.from({length:n},(_,i)=>t==='ultra'?opt((i+1)*10,(i+1)*10+' 分钟'):opt(i+1,'D+'+(i+1))).join('')
    el('Lead').value=t==='ultra'?60:n
    replay()
  }
  for(const id of ['atlasQuick','atlasForecast']){
    document.getElementById(id).onclick=()=>{
      location.hash='atlas'
      if(el('Mode')&&el('Mode').value!=='run'){
        el('Mode').value='run'
        el('Mode').onchange()
      }
    }
  }
  window.windAtlas=()=>{
    if(pane.children.length)return
    if(location.protocol==='file:'){pane.textContent='请启动 WindDesk 本地服务。';return}
    pane.innerHTML=`
      <div class="atRow"><strong>风迹算法 <small>／ 十机总功率</small></strong>
      <select id="atMode" aria-label="工作模式"><option value="run">日前预测</option><option value="replay">三任务验证回放</option></select>
      <button id="atDesktop" title="打开随附的跨平台 Wind Atlas 本地客户端">启动 Wind Atlas 桌面端</button></div>
      <div class="panel">
      <div id="atRun"><div class="atRow"><label>主算法 <select id="atModel"><option value="LightGBM">风速梯度树</option><option value="Spline">风速样条曲线</option></select></label>
      <button class="active" id="atImport">导入气象并预测</button><input type="file" id="atFile" accept=".json" hidden>
      <button id="atDemo">计算内置示例</button><label>保存批次 <select id="atHistory"></select></label></div>
      <p>选择采集程序生成的 request.json。两种算法同时计算，自动保存到本机。示例使用固定历史批次，结果仅用于研究。</p></div>
      <div id="atReplay" hidden><div class="atRow">
      <label>任务 <select id="atTask"><option value="ultra">超短期</option><option value="day">日前</option><option value="medium">中期</option></select></label>
      <label>提前量 <select id="atLead"></select></label><label>目标日期 <select id="atDate"></select></label></div></div>
      <div role="alert" id="atError"></div><div id="atResult" hidden></div></div>`
    el('Mode').onchange=()=>{
      const replaying=el('Mode').value==='replay'
      el('Run').hidden=replaying
      el('Replay').hidden=!replaying
      if(replaying)task()
      else if(el('History').value)el('History').onchange()
      else el('Demo').click()
    }
    el('Desktop').onclick=async()=>{
      try{await call({action:'launch'});el('Error').textContent='已启动 Wind Atlas 桌面端，浏览器将打开独立本地页面。'}
      catch(e){el('Error').textContent=e.message}
    }
    el('Task').onchange=task
    el('Lead').onchange=replay
    el('Date').onchange=el('Model').onchange=render
    el('History').onchange=()=>load({action:'read',id:Number(el('History').value)})
    el('Demo').onclick=()=>load({action:'demo'})
    el('Import').onclick=()=>el('File').click()
    el('File').onchange=async e=>{
      const file=e.target.files[0]
      if(!file)return
      e.target.value=''
      try{
        if(file.size>30000)throw Error()
        await load({action:'run',request:JSON.parse(await file.text())})
      }catch{el('Error').textContent='请使用有效的 request.json 气象文件（小于 30 KB）。'}
    }
    const id=++serial
    call({action:'list'}).then(list=>{
      if(id!==serial)return
      if(list.length)load({action:'read',id:list[0].id})
      else el('Demo').click()
    }).catch(e=>{el('Error').textContent=e.message})
  }
})()
