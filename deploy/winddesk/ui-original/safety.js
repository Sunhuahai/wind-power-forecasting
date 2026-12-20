;(async()=>{
 if(location.protocol==='file:')return
 const el=id=>document.getElementById(id),box=el('safety'),pick=el('snapshots'),status=el('safetyStatus')
 const labels={manual:'手动',before:'还原前',exit:'退出',auto:'启动'}
 box.hidden=false
 async function refresh(){
  const {items,notice}=await (await fetch('/api/safety')).json()
  if(items.length){
   pick.disabled=false
   pick.replaceChildren(...items.map(x=>new Option(x.time+' · '+labels[x.kind]+' · '+(x.size/1048576).toFixed(1)+' MB',x.id)))
   el('restore').disabled=false
  }else{
   pick.replaceChildren(new Option('暂无备份（请先点击“立即备份”）',''))
   pick.disabled=true
   el('restore').disabled=true
   if(!status.textContent)status.textContent='当前工作区尚无备份副本，可点击“立即备份”创建首个备份。'
  }
  if(notice.length&&!el('recoveryNotice')){
   const banner=document.createElement('div')
   banner.id='recoveryNotice';banner.setAttribute('role','alert')
   banner.style.cssText='background:#fff0cc;color:#663900;padding:12px 18px;margin-bottom:16px;border-radius:8px'
   banner.textContent=notice.join(' ')
   document.querySelector('main').prepend(banner)
  }
 }
 for(const action of ['backup','restore','shutdown'])el(action).onclick=async()=>{
  if(action==='restore'&&!pick.value)return
  if(action==='restore'&&!confirm('还原 '+pick.selectedOptions[0].text+'？将替换全部本机数据，当前工作区会先自动备份。'))return
  if(action==='shutdown'&&!confirm('备份并停止本机服务？所有标签页都将断开。'))return
  box.querySelectorAll('button,select').forEach(b=>b.disabled=true)
  status.textContent='正在处理，请保持窗口开启…'
  try{
   const response=await fetch('/api/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:pick.value})})
   const data=await response.json()
   if(data.error)throw Error(data.error)
   if(action==='restore')return location.reload()
   if(action==='shutdown'){
    document.body.replaceChildren()
    document.body.style.cssText='display:block;padding:12vw'
    document.body.textContent='工作区已备份，本机服务已停止。可以关闭此页面。'
    return
   }
   status.textContent='备份已完成，可将列表中的最新副本复制到其他磁盘。'
  }catch(e){status.textContent='未完成 · '+e.message}
  box.querySelectorAll('button,select').forEach(b=>b.disabled=false)
  await refresh()
 }
 try{await refresh()}catch{status.textContent='无法读取备份列表，请检查本机服务。'}
})()
