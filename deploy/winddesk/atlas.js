;(() => {
  const pane = document.getElementById('atlas')
  if (!pane) return
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
  const sum = values => values.reduce((a, b) => a + b, 0)
  const fmt = (v, d = 2) => Number.isFinite(Number(v)) ? Number(v).toFixed(d) : '—'
  const tasks = [
    {id:'ultra_short', replay:'ultra', name:'超短期', leadLabel:'提前量', threshold:60},
    {id:'day_ahead', replay:'day', name:'日前', leadLabel:'提前量', threshold:60},
    {id:'medium_term', replay:'medium', name:'中期', leadLabel:'提前日', threshold:40},
  ]
  const state = {
    task:'day_ahead', mode:'run', model:'v7_us_01_ifs_spatial_3x3_rolling',
    dates:[], date:'', lead:'', replayLead:'', replay:null, replayLoading:false,
    output:null, outputs:{}, outputDemo:false, catalog:null, catalogError:'', history:[],
    job:null, jobTimer:0, error:'', notice:'', importing:false, portableResults:{},
    ultraLead:60, mediumLead:4, launched:false,
  }
  const taskInfo = id => tasks.find(t => t.id === id) || tasks[1]
  const el = id => document.getElementById('at'+id)
  const safe = (fn) => { try { return fn() } catch (error) { state.error = error.message || String(error); render(); } }
  async function call(params, timeout = 30000) {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeout)
    try {
      const response = await fetch('/api/atlas', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify(params), signal:controller.signal})
      if (!response.ok) throw Error('本地服务不可用')
      const result = await response.json()
      if (result.error) throw Error(result.error)
      return result
    } catch (e) {
      throw Error(e.name === 'AbortError' ? '本地推理任务等待超时，可稍后在后台完成后重试' : e.message)
    } finally { clearTimeout(timer) }
  }
  const demoMask = {active:false, station:'', map:{}, scheduled:false}
  async function initDemoMask(){
    try {
      const response = await fetch('/api/workspace')
      if (!response.ok) return
      const workspace = await response.json()
      if (!workspace.demo) return
      demoMask.active = true
      demoMask.station = workspace.station || ''
      const ids = Object.keys(workspace.turbines || {}).sort()
      ids.forEach((id, i) => { demoMask.map[id] = '机组' + String(i + 1).padStart(2, '0') })
      applyDemoMask()
      const observer = new MutationObserver(() => {
        if (demoMask.scheduled) return
        demoMask.scheduled = true
        setTimeout(() => { demoMask.scheduled = false; applyDemoMask() }, 30)
      })
      observer.observe(document.body, {childList:true, subtree:true, characterData:true})
    } catch {}
  }
  function maskText(text){
    if (!demoMask.active || !text) return text
    let out = demoMask.station ? text.split(demoMask.station).join('示范风电场') : text
    for (const [id, alias] of Object.entries(demoMask.map)) {
      const pattern = new RegExp('\\b' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g')
      out = out.replace(pattern, alias)
    }
    return out.replace(/\b24\.75\b/g, '已隐藏').replace(/\b109\.75\b/g, '已隐藏')
  }
  function applyDemoMask(){
    if (!demoMask.active) return
    document.title = maskText(document.title)
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    const nodes = []
    while (walker.nextNode()) nodes.push(walker.currentNode)
    for (const node of nodes) {
      const parent = node.parentElement
      if (!parent || ['SCRIPT','STYLE','NOSCRIPT'].includes(parent.tagName)) continue
      const masked = maskText(node.nodeValue)
      if (masked !== node.nodeValue) node.nodeValue = masked
    }
    for (const el of document.querySelectorAll('[title],[aria-label],[placeholder]')) {
      for (const attr of ['title','aria-label','placeholder']) {
        const value = el.getAttribute(attr)
        if (value) { const masked = maskText(value); if (masked !== value) el.setAttribute(attr, masked) }
      }
    }
  }
  async function refreshWorkspaceMask(){
    if (!demoMask.active) return
    applyDemoMask()
    await Promise.resolve()
    applyDemoMask()
  }
  function portableFor(){
    const p = state.catalog?.portable?.[state.task]
    if (p) return p
    const model = selectedModel()
    return {available: !!(model?.available), target_day: model?.portable_target_day || null,
            reason: model?.portable_reason || '未导出可携带权重'}
  }
  function mount() {
    pane.innerHTML = `
      <div class="atTop">
        <strong>风迹算法 <small>十机总功率</small></strong>
        <div class="atSeg" id="atTasks" role="tablist" aria-label="任务"></div>
        <div class="atSeg" id="atModes" role="tablist" aria-label="工作模式"></div>
      </div>
      <div class="atMeta" id="atMeta"></div>
      <div class="atGrid2">
        <div class="atMainCol">
        <section class="panel">
          <div class="atChartHead"><h3 id="atChartTitle">日前功率预测</h3>
            <span id="atChartBadge" class="atBadge">预测试算</span></div>
          <div class="atChips" id="atModelChips" aria-label="主算法选择"></div>
          <div class="atRow" id="atReplayControls" style="display:flex;gap:8px;flex-wrap:wrap;align-items:center"></div>
          <div id="atRunControls" style="display:flex;gap:8px;flex-wrap:wrap;align-items:center"></div>
          <div class="atLegend" id="atLegend"></div>
          <div class="atChartWrap" id="atChart"></div>
          <div class="atReadout" id="atRead"></div>
          <div class="atStats" id="atStats"></div>
          <p class="atNote" id="atChartNote"></p>
        </section>
        <section class="panel" id="atBatchCard"></section>
        </div>
        <div class="atSide">
          <section class="panel" id="atModelCard"></section>
          <section class="panel" id="atTrustCard"></section>
          <section class="panel" id="atInputCard"></section>
        </div>
      </div>`
    el('Tasks').innerHTML = tasks.map(t => `<button type="button" data-task="${t.id}">${esc(t.name)}</button>`).join('')
    el('Modes').innerHTML = `<button type="button" data-mode="run">预测试算</button><button type="button" data-mode="replay">验证回放</button>`
    el('Tasks').onclick = e => { const b = e.target.closest('button'); if (b) selectTask(b.dataset.task) }
    el('Modes').onclick = e => { const b = e.target.closest('button'); if (b) selectMode(b.dataset.mode) }
    el('ModelChips').onclick = e => { const b = e.target.closest('button'); if (b) { state.model = b.dataset.model; render() } }
  }
  function selectTask(id) { state.task = id; state.error = ''; state.notice = ''; state.output = state.outputs[id] || null; state.replay = null; state.job = null; state.model = ''; state.replayLead = ''; updateDateForTask(); syncDefaultModel(); render(); loadTaskData() }
  function selectMode(mode) { state.mode = mode; state.error = ''; state.notice = ''; render(); if (mode === 'replay' && !state.replay) loadReplay() }
  function taskModels() { return state.catalog?.models?.[state.task]?.models || [] }
  function syncDefaultModel() {
    const models = taskModels()
    const champion = models.find(m => m.role === 'champion')
    const fallback = models.find(m => m.role === 'fallback')
    const chosen = models.some(m => m.id === state.model) ? state.model : (champion?.id || fallback?.id || '')
    state.model = chosen
  }
  function selectedModel() { return taskModels().find(m => m.id === state.model) || taskModels().find(m => m.role === 'champion') || taskModels()[0] || null }
  async function loadCatalog() {
    try {
      state.catalog = await call({action:'champions'})
      state.catalogError = ''
      syncDefaultModel()
    } catch (e) { state.catalogError = e.message }
    render()
  }
  async function loadHistory() {
    try { state.history = await call({action:'list'}) } catch (e) { state.history = [] }
    renderBatch()
  }
  async function loadTaskData() {
    if (!state.catalog) await loadCatalog()
    if (state.mode === 'replay') await loadReplay()
    render()
  }
  async function loadReplay() {
    state.replayLoading = true; render()
    try {
      const data = await call({action:'replay', task:taskInfo(state.task).replay, lead:Number(currentReplayLead())})
      state.replay = data
      const dates = Object.keys(data).sort()
      if (!dates.includes(state.date)) state.date = dates[dates.length - 1] || ''
      state.dates = dates
      state.error = ''
    } catch (e) { state.error = e.message; state.replay = null }
    finally { state.replayLoading = false; render() }
  }
  function currentReplayLead() {
    if (state.task === 'ultra_short') return Number(state.replayLead || state.ultraLead || 60)
    if (state.task === 'medium_term') return Number(state.replayLead || state.mediumLead || 4)
    return 1
  }
  function onReplayLeadChange(value) {
    if (state.task === 'ultra_short') state.ultraLead = Number(value)
    else if (state.task === 'medium_term') state.mediumLead = Number(value)
    state.replayLead = Number(value)
    loadReplay()
  }
  async function loadOutput(params) {
    state.error = ''; state.notice = '正在本机计算…'; render()
    try {
      state.output = await call(params, 90000)
      state.outputs[state.task] = state.output
      state.outputDemo = params.action === 'demo'
      state.notice = ''
    } catch (e) { state.error = e.message; state.notice = '' }
    render()
  }
  async function startChampionInfer() {
    const model = selectedModel()
    const portable = portableFor()
    if (!model || model.role === 'fallback') { state.error = '当前选择的是后备模型；请在日前面板导入 GFS request.json 或切换主力模型'; render(); return }
    if (model.role !== 'champion') { state.error = '该对照算法用于验证回放，不提供在线推理'; render(); return }
    if (!portable.available || portable.target_day !== state.date) {
      state.error = portable.available
        ? `可携带主力制品仅覆盖 ${portable.target_day || '未知日期'}，当前目标日未导出输入切片`
        : (portable.reason || '尚未导出自有可信权重与变换制品，不能把验证复跑当作在线推理')
      render(); return
    }
    if (!state.date) { state.error = '请先选择验证目标日期'; render(); return }
    state.error = ''; state.notice = '正在提交可携带主力推理任务（无需训练库/数据库）…'; render()
    try {
      state.job = await call({action:'champion_infer', task:state.task, target_day:state.date})
      state.notice = '推理任务已启动，正在后台加载历史训练窗与特征…'
      pollJob()
    } catch (e) { state.error = e.message; state.notice = ''; }
    render()
  }
  function pollJob() {
    clearTimeout(state.jobTimer)
    if (!state.job?.job_id) return
    state.jobTimer = setTimeout(async () => {
      try {
        state.job = await call({action:'champion_job', job_id:state.job.job_id})
        if (state.job.state === 'done') {
          state.notice = '可携带模型推理完成。'
          const result = state.job.result || state.job
          if (result.series) {
            state.portableResults[state.task] = {series: result.series,
              comparison: state.job.comparison || result.comparison || null,
              summary: result.summary || null, target_day: result.target_day || state.date}
          }
        }
        else if (state.job.state === 'error') { state.error = state.job.error || '推理失败'; state.notice = '' }
        else pollJob()
      } catch (e) { state.error = e.message; state.notice = '' }
      render()
    }, 1200)
  }
  function confidenceText(calibration) {
    if (!calibration) return '—'
    if (calibration.probability == null) return calibration.note || '样本不足，不输出概率'
    return `${(calibration.probability * 100).toFixed(1)}%（${calibration.hits}/${calibration.days} 个完整日）`
  }
  function decisionFor(model) {
    const input = state.catalog?.inputs?.[state.task]
    const ready = !!input?.ready
    if (!model) return {name:'未配置', degraded:true, reason:'模型目录不可用'}
    if (model.role === 'fallback') return {name:model.name, degraded:true, reason:'后备模型：缺少主力可携带权重或输入时可用，不用于正式精度判断'}
    const portable = portableFor()
    if (model.role === 'baseline') return {name:model.name, degraded:true, reason:'对照算法仅用于验证回放，不作为在线主力推理'}
    if (model.available && portable.available && portable.target_day === state.date)
      return {name:model.name, degraded:false, reason:'可携带权重、变换与该目标日输入切片校验通过，无需训练库/数据库', portable_ready:true}
    const why = []
    if (!portable.available) why.push(portable.reason || '尚未导出自有可信权重与变换制品')
    else if (portable.target_day !== state.date) why.push(`可携带制品仅覆盖 ${portable.target_day || '未知日期'}，当前目标日未导出输入切片`)
    if (!ready) why.push(...(input?.missing || ['输入未就绪']))
    return {name:model.name, degraded:true, reason:why.join('；') || '可携带制品未就绪'}
  }
  function renderMeta() {
    const info = taskInfo(state.task), model = selectedModel()
    const input = state.catalog?.inputs?.[state.task]
    const dataTime = input?.data_time
    const pr = state.portableResults[state.task]
    const stamp = state.mode === 'replay' ? (state.date || '未选择日期')
      : (pr ? `固定验证切片 ${state.date}` : (state.output?.output?.received_at || state.output?.output?.generated || state.date || '—'))
    const badge = state.mode === 'replay' ? '验证集回放' : (pr ? '可携带主力推理' : '预测试算')
    const resultDate = state.mode === 'replay' ? state.date : (pr?.target_day || state.output?.output?.target_day || '—')
    el('Meta').innerHTML = `
      <span>任务 <b>${esc(info.name)}</b></span>
      <span>当前算法 <b>${esc(model?.name || '—')}</b></span>
      <span>验证目标日 <b>${esc(state.date || '—')}</b></span>
      <span>目标结果日 <b>${esc(resultDate)}</b></span>
      <span>数据时间 <b>${esc(String(stamp).replace('T',' ').slice(0,16))}</b></span>
      <span>口径 <b>原生 10 分钟研究代理</b></span>
      <span class="atBadge ${state.mode === 'replay' ? '' : (pr ? 'live' : 'warn')}">${esc(badge)}</span>`
  }
  function todayText() {
    const d = new Date(Date.now() + 28800000)
    return d.toISOString().slice(0, 10)
  }
  function renderChips() {
    const models = taskModels()
    el('ModelChips').innerHTML = models.map(m => {
      const role = m.role === 'champion' ? '主力' : m.role === 'fallback' ? '后备' : (m.role === 'baseline' ? '基线' : '对照')
      const suffix = m.available === false ? ' · 不可用' : ''
      return `<button type="button" class="atChip ${m.id === state.model ? 'on' : ''}" data-model="${esc(m.id)}" title="${esc(m.name)}">${esc(m.name)}<small>${role}${suffix}</small></button>`
    }).join('') || '<span class="atNote">模型目录加载中…</span>'
    el('Tasks').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.task === state.task))
    el('Modes').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.mode === state.mode))
  }
  function renderControls() {
    const info = taskInfo(state.task)
    if (state.mode === 'replay') {
      const leadOptions = state.task === 'ultra_short'
        ? [10,20,30,60,90,120,180,240].map(v => `<option value="${v}" ${Number(currentReplayLead()) === v ? 'selected' : ''}>${v} 分钟</option>`).join('')
        : state.task === 'medium_term'
        ? [1,2,3,4,5,6,7].map(v => `<option value="${v}" ${Number(currentReplayLead()) === v ? 'selected' : ''}>D+${v}</option>`).join('')
        : `<option value="1" selected>D+1</option>`
      el('ReplayControls').style.display = 'flex'
      el('ReplayControls').innerHTML = `
        <label>提前量 <select id="atReplayLead">${leadOptions}</select></label>
        <label>共同完整日 <select id="atReplayDate">${state.dates.map(d => `<option value="${d}" ${d === state.date ? 'selected' : ''}>${d}</option>`).join('') || '<option>加载中…</option>'}</select></label>
        <button type="button" id="atReplayReload">刷新回放</button>`
      el('ReplayLead').onchange = e => onReplayLeadChange(e.target.value)
      el('ReplayDate').onchange = e => { state.date = e.target.value; render() }
      el('ReplayReload').onclick = loadReplay
      el('RunControls').style.display = 'none'
      el('RunControls').innerHTML = ''
    } else {
      el('ReplayControls').style.display = 'none'
      el('ReplayControls').innerHTML = ''
      const model = selectedModel()
      const portable = portableFor()
      const canInfer = model?.role === 'champion' && portable.available && portable.target_day === state.date
      el('RunControls').style.display = 'flex'
      el('RunControls').innerHTML = `
        <label>验证目标日 <select id="atTargetDate">${(state.catalog?.inputs?.[state.task]?.data_time ? dateRangeForTask() : []).map(d => `<option value="${d}" ${d === state.date ? 'selected' : ''}>${d}</option>`).join('')}</select></label>
        <button type="button" class="atPrimary" id="atInfer" ${canInfer ? '' : 'disabled'}>${model?.role === 'champion' ? '运行可携带主力推理' : '运行所选模型推理'}</button>
        ${state.task === 'day_ahead' ? '<button type="button" id="atImport">导入 GFS 气象并预测</button><input type="file" id="atFile" accept=".json" hidden><button type="button" id="atDemo">内置示例</button>' : ''}`
      el('TargetDate').onchange = e => { state.date = e.target.value; render() }
      el('Infer').onclick = startChampionInfer
      if (state.task === 'day_ahead') {
        el('Import').onclick = () => el('File').click()
        el('File').onchange = async e => {
          const file = e.target.files[0]; if (!file) return; e.target.value = ''
          if (file.size > 30000) { state.error = '请选择采集程序生成的 request.json 气象文件（小于 30 KB）'; render(); return }
          try { await loadOutput({action:'run', request:JSON.parse(await file.text())}) }
          catch (err) { state.error = '气象文件格式无效：' + err.message; render() }
        }
        el('Demo').onclick = () => loadOutput({action:'demo'})
      }
    }
  }
  function dateRangeForTask() {
    const input = state.catalog?.inputs?.[state.task]
    const start = input?.data_time?.validation_start
    const endExclusive = input?.data_time?.validation_end_exclusive
    if (!start || !endExclusive) return state.date ? [state.date] : []
    const out = []
    const end = new Date(endExclusive + 'T00:00:00Z')
    for (let d = new Date(start + 'T00:00:00Z'); d < end; d.setUTCDate(d.getUTCDate() + 1)) out.push(d.toISOString().slice(0, 10))
    return out.reverse()
  }
  function renderSide() {
    const baseInput = state.catalog?.inputs?.[state.task] || {}
    const customMissing = []
    if (!portableFor().available && portableFor().reason) customMissing.push(portableFor().reason)
    const input = {...baseInput, target_day: state.date || baseInput.target_day,
      ready: !!(portableFor().available && portableFor().target_day === state.date),
      missing: (portableFor().available && portableFor().target_day === state.date) ? [] :
        [`验证日 ${state.date || '—'} 尚无已导出的可携带输入切片与权重`],
      actions: (portableFor().available && portableFor().target_day === state.date) ? [] :
        ['当前仅 V7 超短期固定验证日具备可携带切片；请在授权开发环境导出该任务/目标日制品，不能把固定验证切片当作实时预测']}
    const model = selectedModel()
    const decision = decisionFor(model)
    const portable = portableFor()
    const portableResult = state.portableResults[state.task]
    const cal = model?.calibration
    const rec = state.catalog?.recommendations?.[state.task]
    const dataTime = input?.data_time
    const panelLabel = state.mode === 'replay'
      ? '验证集回放（独立冻结口径）'
      : portableResult ? '可携带主力推理（无训练库/无数据库）'
      : state.output ? '轻量 GFS 后备试算（未调用主力）'
      : '尚未运行面板推理'
    const statusLabel = state.mode === 'replay' ? '回放口径（非在线预测）'
      : portableResult ? '可携带主力推理完成'
      : state.output ? '降级：当前展示轻量后备'
      : decision.degraded ? '降级：主力可携带制品未就绪' : '可携带主力就绪（尚未运行）'
    const statusClass = (state.mode === 'replay' || portableResult) ? 'atOk' : 'atWarn'
    const portableLabel = portable.available
      ? `已校验 · 覆盖 ${portable.target_day || '未知日期'}`
      : (portable.reason || '未导出可携带权重')
    el('ModelCard').innerHTML = `
      <div class="atCardTitle"><h4>模型与降级</h4><small>${esc(taskInfo(state.task).name)}</small></div>
      <div class="atList">
        <div class="atKV"><span>当前选择</span><b>${esc(model?.name || '—')}</b></div>
        <div class="atKV"><span>面板实际采用</span><b>${esc(panelLabel)}</b></div>
        <div class="atKV"><span>可携带权重</span><b class="${portable.available ? 'atOk' : 'atWarn'}">${esc(portableLabel)}</b></div>
        <div class="atKV"><span>状态</span><b class="${statusClass}">${esc(statusLabel)}</b></div>
        <div class="atKV"><span>原因</span><b>${esc(decision.reason)}</b></div>
        <div class="atKV"><span>数据时间</span><b>${esc(dataTime ? `${dataTime.validation_start} ～ ${dataTime.validation_end_exclusive}` : '—')}</b></div>
      </div>
      ${state.catalogError ? `<div class="atWarn">${esc(state.catalogError)}</div>` : ''}
      ${state.catalog?.degraded_runtime ? `<div class="atWarn">${esc(state.catalog.degraded_runtime)}</div>` : ''}`
    el('TrustCard').innerHTML = `
      <div class="atCardTitle"><h4>可信度与推荐</h4><small>独立校准</small></div>
      <div class="atList">
        <div class="atKV"><span>历史达标频率</span><b>${esc(confidenceText(cal))}</b></div>
        <div class="atKV"><span>阈值口径</span><b>${esc(model ? `${Math.round(model.threshold * 100)}% 研究代理` : '—')}</b></div>
        <div class="atKV"><span>校准依据</span><b>${esc(cal?.basis || '—')}</b></div>
        <div class="atKV"><span>推荐依据</span><b>${rec ? `${rec.same_sample_days} 个共同前向日` : '—'}</b></div>
      </div>
      ${cal?.probability == null ? `<div class="atWarn">${esc(cal?.note || '该算法历史样本不足，不显示概率')}</div>` : ''}
      ${rec && rec.delta_vs_champion != null ? `<p class="atNote">前向选择相对固定主力：${fmt(rec.delta_vs_champion * 100, 2)} pp；选中主力 ${Math.round((rec.champion_selection_share || 0) * 100)}%。${rec.delta_vs_champion <= 0 ? '历史前向未超过固定主力，不自动切换。' : '需同样本继续验证，不据此承诺收益。'}</p>` : ''}`
    el('InputCard').innerHTML = `
      <div class="atCardTitle"><h4>输入与采集状态</h4><small>缺源提示</small></div>
      <div class="atList">
        <div class="atKV"><span>验证目标日切片</span><b class="${input.ready ? 'atOk' : 'atWarn'}">${input.ready ? '可携带切片就绪（固定历史验证）' : '未导出 / 不可用'}</b></div>
        <div class="atKV"><span>验证目标日</span><b>${esc(state.date || '—')}</b></div>
        <div class="atKV"><span>当前实时采集 D+1</span><b>${esc(baseInput.nwp_sync?.target_day ? `${baseInput.nwp_sync.target_day} · ${baseInput.nwp_sync.ok ? '七源齐备' : '未齐备'} · 未接入实时特征切片` : '本机未发现七源账本')}</b></div>
      </div>
      ${(input.missing || []).map(x => `<div class="atWarn">${esc(x)}</div>`).join('')}
      ${(input.actions || []).slice(0, 2).map(x => `<p class="atNote">${esc(x)}</p>`).join('')}
      ${input.ready ? '<p class="atNote">当前为固定历史验证目标日与验证输入切片；它不等同于实时预测，也不读取未来实测标签。</p>' : '<p class="atNote">当前实时采集仅表示气象源账本状态，尚未接入实时逐机 SCADA/特征 builder，不宣称可实时主力预测。</p>'}`
    el('BatchCard').innerHTML = `
      <div class="atCardTitle"><h4>本机批次</h4><small>预测与回放分离</small></div>
      <div class="atActions"><label>历史批次 <select id="atHistory">${state.history.map(r => `<option value="${r.id}" ${state.output?.id === r.id ? 'selected' : ''}>#${r.id} · ${esc(r.target || '示例')} · ${esc(String(r.created || '').slice(5,16).replace('T',' '))}</option>`).join('') || '<option value="">暂无</option>'}</select></label></div>
      ${state.mode === 'replay' ? '<p class="atNote">当前为验证回放：展示已冻结的验证曲线，不代表本次实时预测。</p>' : '<p class="atNote">日前面板展示当前起报的轻量 GFS 试算；主力新数据推理在独立任务中运行并记录比对。</p>'}
      ${state.notice ? `<div class="atJob">${esc(state.notice)}</div>` : ''}
      ${state.job ? `<div class="atJob">任务 ${esc(state.job.state)}${state.job.comparison ? ` · 导出时验证最大差 ${fmt(state.job.comparison.max_abs_diff_kw, 4)} kW · ${state.job.comparison.samples} 点` : ''}${state.job.error ? ` · ${esc(state.job.error)}` : ''}</div>` : ''}
      ${state.error ? `<div class="atError" role="alert">${esc(state.error)}</div>` : ''}`
    const hist = el('History')
    if (hist) hist.onchange = () => { if (hist.value) call({action:'read', id:Number(hist.value)}).then(r => { state.output = r; state.outputs[state.task] = r; state.outputDemo = false; render() }).catch(e => { state.error = e.message; render() }) }
  }
  function renderLegend(names) {
    const items = []
    if (names.actual != null) items.push('<span class="actual"><i></i>实测功率</span>')
    if (names.prediction) items.push(`<span><i></i>${esc(names.prediction)}</span>`)
    if (names.comparison) items.push(`<span class="cmp"><i></i>${esc(names.comparison)}</span>`)
    if (names.extra) items.push(`<span class="other"><i></i>${esc(names.extra)}</span>`)
    items.push('<span class="atNote">单位：功率 MW / 能量 MWh</span>')
    el('Legend').innerHTML = items.join('')
  }
  function drawChart(series, labels, title) {
    const wrap = el('Chart')
    const all = Object.values(series).flat().filter(v => Number.isFinite(Number(v)))
    if (!all.length) { wrap.innerHTML = `<div class="atEmpty">${esc(title || '当前没有可绘制的曲线')}</div>`; el('Read').textContent=''; return }
    const maxV = Math.max(5, Math.ceil(Math.max(...all) / 5) * 5)
    const n = labels.length || 24
    const W = 920, H = 280, L = 46, R = 16, T = 16, B = 30
    const x = i => L + (W - L - R) * i / Math.max(1, n - 1)
    const y = v => H - B - (H - T - B) * (Number(v) || 0) / maxV
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title || '功率曲线')}">`
    for (let g = 0; g <= 5; g++) {
      const v = maxV * g / 5, yy = y(v)
      svg += `<path d="M${L} ${yy}H${W - R}" stroke="var(--at-grid)" stroke-width="1"/>`
      svg += `<text x="${L - 7}" y="${yy + 4}" text-anchor="end">${fmt(v, 0)}</text>`
    }
    const step = n > 24 ? Math.ceil(n / 12) : (n > 12 ? 2 : 4)
    for (let i = 0; i < n; i += step) svg += `<text x="${x(i)}" y="${H - 9}" text-anchor="middle">${esc(labels[i])}</text>`
    const order = Object.keys(series)
    order.forEach((key, idx) => {
      const vals = series[key].map((v, i) => `${x(i)},${y(v)}`).join(' ')
      const stroke = key === 'actual' ? '#0a9b70' : (idx === 0 ? 'var(--at-accent)' : (idx === 1 ? '#c28629' : '#7f8fa8'))
      const width = key === 'actual' ? 2.6 : (idx === 0 ? 2.2 : 1.7)
      const dash = key === 'actual' || idx === 0 ? '' : `stroke-dasharray="${idx === 1 ? '5 4' : '2 4'}"`
      svg += `<polyline fill="none" stroke="${stroke}" stroke-width="${width}" ${dash} points="${vals}"/>`
    })
    svg += `<line id="atHoverLine" x1="0" y1="${T}" x2="0" y2="${H - B}" stroke="var(--at-muted)" stroke-width="1" opacity="0"/>`
    svg += `<circle id="atHoverDot" r="4" fill="var(--at-accent)" opacity="0"/>`
    svg += `</svg>`
    wrap.innerHTML = svg
    const read = i => {
      const idx = Math.max(0, Math.min(n - 1, i))
      el('Read').textContent = `${labels[idx]}　` + order.map(k => `${seriesName(k)} ${fmt(series[k][idx], 2)} MW`).join('　·　')
      const line = el('HoverLine'), dot = el('HoverDot')
      if (line && dot) { const xx = x(idx); line.setAttribute('x1', xx); line.setAttribute('x2', xx); line.setAttribute('opacity', '.55'); dot.setAttribute('cx', xx); dot.setAttribute('cy', y(series[order[0]][idx])); dot.setAttribute('opacity', '1') }
    }
    const svgEl = wrap.querySelector('svg')
    svgEl.onpointermove = e => {
      const box = svgEl.getBoundingClientRect()
      const px = (e.clientX - box.left) / box.width * W
      const idx = Math.round((px - L) / (W - L - R) * Math.max(1, n - 1))
      read(idx)
    }
    svgEl.onpointerleave = () => { el('Read').textContent = ''; const line = el('HoverLine'), dot = el('HoverDot'); if (line) line.setAttribute('opacity','0'); if (dot) dot.setAttribute('opacity','0') }
    read(Math.max(0, series[order[0]].indexOf(Math.max(...series[order[0]]))))
    el('ChartNote').textContent = seriesNote
  }
  let seriesNote = ''
  let nameMap = {actual:'实测'}
  function seriesName(key) { return nameMap[key] || key }
  function renderReplayChart() {
    const info = taskInfo(state.task)
    const row = state.replay?.[state.date]
    const names = {actual:'实测'}
    if (!row) {
      el('Stats').innerHTML = ''
      renderLegend({})
      drawChart({}, [], state.replayLoading ? '正在读取验证回放…' : '暂无验证回放数据')
      el('ChartTitle').textContent = `${info.name}验证回放`
      el('ChartBadge').textContent = '验证集回放 · 已冻结'
      el('ChartBadge').className = 'atBadge'
      return
    }
    const series = {actual:row.actual}
    nameMap = {actual:'实测'}
    const curveKeys = Object.keys(row.curves)
    curveKeys.forEach((key, i) => {
      series[key] = row.curves[key]
      nameMap[key] = modelDisplayName(key)
    })
    const labels = Array.from({length: row.actual.length}, (_, i) => String(i).padStart(2, '0') + ':00')
    const model = selectedModel()
    const stats = []
    const threshold = info.threshold / 100
    curveKeys.forEach((key, i) => {
      const mae = sum(row.curves[key].map((v, j) => Math.abs(v - row.actual[j]))) / Math.max(1, row.actual.length)
      const score = row.scores?.[key]
      stats.push(`<div><small>${esc(nameMap[key])}${score != null ? ` · 当日准确率 ${fmt(score, 2)}%` : ''}</small><b>${fmt(mae, 2)}<small> MW MAE</small></b></div>`)
    })
    stats.push(`<div><small>目标日</small><b>${esc(state.date)}</b></div>`)
    el('Stats').innerHTML = stats.join('')
    renderLegend({actual:true, prediction:nameMap[curveKeys[0]], comparison:nameMap[curveKeys[1]], extra:curveKeys[2] ? nameMap[curveKeys[2]] : null})
    seriesNote = `验证集回放 · 十机合计小时均值 · 共同完整日 ${state.dates.length} 天 · 口径为原生 10 分钟广西研究代理，非正式考核。`
    drawChart(series, labels, `${state.date} ${info.name}验证回放`)
    el('ChartTitle').textContent = `${state.date} ${info.name}验证回放`
    el('ChartBadge').textContent = `验证集回放 · 提前${state.task === 'medium_term' ? '日' : '量'} ${currentReplayLead()}`
    el('ChartBadge').className = 'atBadge'
  }
  function modelDisplayName(key) {
    const map = {V7:'空间风场网络',V38:'多源时序融合',V33:'分时效加权融合',V6:'集合风场融合',V2:'历史功率对照',V40:'时序注意力对照'}
    return map[key] || key
  }
  function renderRunChart() {
    const info = taskInfo(state.task)
    const portableResult = state.portableResults[state.task]
    if (state.mode !== 'replay' && portableResult?.series) {
      const result = portableResult.series
      const values = result.values_mw || []
      const labels = result.labels || []
      const peak = values.length ? Math.max(...values) : 0
      const mean = values.length ? sum(values) / values.length : 0
      const energy = sum(values) / 6
      const diff = portableResult.comparison?.max_abs_diff_kw
      nameMap = {portable: '空间风场网络（可携带推理）'}
      el('Stats').innerHTML = `
        <div><small>十机平均功率</small><b>${fmt(mean, 2)}<small> MW</small></b></div>
        <div><small>峰值功率</small><b>${fmt(peak, 2)}<small> MW</small></b></div>
        <div><small>当日预测电量</small><b>${fmt(energy, 2)}<small> MWh</small></b></div>
        <div><small>导出时验证最大差</small><b>${diff != null ? fmt(diff, 4) : '—'}<small> kW</small></b></div>`
      renderLegend({prediction: nameMap.portable})
      seriesNote = `可携带权重实际新数据推理 · 目标日 ${esc(portableResult.target_day || state.date)} · 提前 ${esc(result.lead_minutes ?? 60)} 分钟 · 单位 MW · 无训练库/无数据库；验证输入切片来自授权验证窗，未读测试集，不显示真实站名/机号。` +
        (diff != null ? ` 导出时验证最大差 ${fmt(diff, 4)} kW。` : '')
      drawChart({portable: values}, labels, `${portableResult.target_day || state.date} 超短期可携带推理`)
      el('ChartTitle').textContent = `${portableResult.target_day || state.date} 超短期可携带推理`
      el('ChartBadge').textContent = '可携带主力 · 无训练库'
      el('ChartBadge').className = 'atBadge live'
      return
    }
    const out = state.output?.output
    if (!out || !out.forecasts) {
      el('Stats').innerHTML = ''
      renderLegend({})
      drawChart({}, [], state.notice || (state.task === 'day_ahead'
        ? '导入 GFS request.json 或点击“内置示例”进行轻量后备试算；主力模型新数据推理请选择验证目标日后运行。'
        : '当前任务的主力模型在侧栏新数据推理运行；验证曲线请切换“验证回放”。'))
      el('ChartTitle').textContent = `${info.name}功率预测`
      el('ChartBadge').textContent = '预测试算'
      el('ChartBadge').className = 'atBadge live'
      return
    }
    const keys = Object.keys(out.forecasts)
    const series = {}
    nameMap = {}
    const display = {LightGBM:'风速梯度树', Spline:'风速样条曲线'}
    keys.forEach((key, i) => { series[key] = out.forecasts[key].power; nameMap[key] = display[key] || key })
    const labels = Array.from({length: series[keys[0]].length}, (_, i) => String(i).padStart(2,'0') + ':00')
    const stats = keys.map(key => {
      const values = series[key]
      const conf = out.forecasts[key].confidence || {}
      return `<div><small>${esc(nameMap[key])} · 预计电量</small><b>${fmt(sum(values), 2)}<small> MWh</small></b><small>历史达标 ${confidenceText(conf)}</small></div>`
    })
    stats.push(`<div><small>双模型分歧</small><b>${fmt(out.disagreement_mw, 2)}<small> MW</small></b></div>`)
    el('Stats').innerHTML = stats.join('')
    renderLegend({prediction:nameMap[keys[0]], comparison:nameMap[keys[1]]})
    seriesNote = `GFS 18Z · 北京时间接收 ${String(out.received_at || '').slice(0,16).replace('T',' ')} · 十机合计小时均值 · 历史达标频率为本算法独立校准，不代表本次正确概率。` +
      (out.advice ? ` 相似日建议：梯度树 ${fmt(out.advice.mae?.[0], 3)} MW，样条 ${fmt(out.advice.mae?.[1], 3)} MW（仅参考，未自动切换）。` : '')
    drawChart(series, labels, `${out.target_day} 日前功率预测`)
    el('ChartTitle').textContent = `${out.target_day} 日前功率预测`
    el('ChartBadge').textContent = (out.example ? '内置示例' : '本机试算') + ' · 轻量 GFS 后备'
    el('ChartBadge').className = 'atBadge'
  }
  function renderBatch() { renderSide() }
  function render() {
    if (demoMask.active) setTimeout(applyDemoMask, 0)
    const model = selectedModel()
    const decision = decisionFor(model)
    const input = state.catalog?.inputs?.[state.task]
    if (!state.catalog && !state.catalogError) state.notice = state.notice || '正在读取模型目录与采集状态…'
    if (!state.catalog?.models) {
      el('ModelCard').innerHTML = `<div class="atCardTitle"><h4>模型与降级</h4></div><p class="atNote">模型目录加载中…</p>`
      el('TrustCard').innerHTML = `<div class="atCardTitle"><h4>可信度与推荐</h4></div><p class="atNote">等待模型目录…</p>`
      el('InputCard').innerHTML = `<div class="atCardTitle"><h4>输入与采集状态</h4></div><p class="atNote">等待采集状态…</p>`
      el('BatchCard').innerHTML = `<div class="atCardTitle"><h4>本机批次</h4></div><p class="atError">${esc(state.catalogError)}</p>`
      el('ChartTitle').textContent = `${taskInfo(state.task).name}功率预测`
      el('ChartBadge').textContent = '预测试算'
      return
    }
    renderMeta(); renderChips(); renderControls(); renderSide()
    if (state.mode === 'replay') renderReplayChart(); else renderRunChart()
  }
  function updateDateForTask() {
    if (!state.date) state.date = '2026-04-19'
    if (state.task === 'ultra_short') { state.ultraLead = state.ultraLead || 60 }
    if (state.task === 'medium_term') { state.mediumLead = state.mediumLead || 4 }
  }
  for (const id of ['atlasQuick', 'atlasForecast']) {
    const b = document.getElementById(id)
    if (b) b.onclick = () => { location.hash = 'atlas' }
  }
  window.windAtlas = async () => {
    if (pane.children.length) return
    if (location.protocol === 'file:') { pane.textContent = '请启动 WindDesk 本地服务。'; return }
    initDemoMask()
    mount()
    updateDateForTask()
    render()
    await Promise.all([loadCatalog(), loadHistory()])
    if (state.task === 'day_ahead' && state.mode === 'run' && !state.output) await loadOutput({action:'demo'})
    render()
    window.addEventListener('resize', () => { if (state.mode === 'replay') renderReplayChart(); else renderRunChart() }, {passive:true})
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden && pane.children.length) render() })
})()
