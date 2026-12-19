/* Original-style WindDesk 1.5 in-place additions: algorithm selection, trust,
 * recommendation, validation-input readiness and demo display masking. */
(() => {
  const panel = document.getElementById('championInline')
  if (!panel) return
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
  const fmt = (v, d = 2) => Number.isFinite(Number(v)) ? Number(v).toFixed(d) : '—'
  const tasks = {
    ultra_short: {label:'超短期', replay:'ultra', threshold:60},
    day_ahead: {label:'日前', replay:'day', threshold:60},
    medium_term: {label:'中期七日', replay:'medium', threshold:40},
  }
  const role = {champion:'主力', baseline:'基线', comparison:'对照', fallback:'后备'}
  const state = {
    task: 'ultra_short', model: '', catalog: null, workspace: null, liveMode: false,
    job: null, timer: 0, error: '', notice: '', results: {},
    mask: {active:false, station:'', map:{}, scheduled:false},
  }

  async function call(params, timeout = 30000) {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeout)
    try {
      const response = await fetch('/api/atlas', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify(params), signal:controller.signal,
      })
      if (!response.ok) throw Error('本地服务不可用')
      const result = await response.json()
      if (result?.error) throw Error(result.error)
      return result
    } catch (e) {
      throw Error(e.name === 'AbortError' ? '本地推理任务等待超时' : e.message)
    } finally { clearTimeout(timer) }
  }

  // ---- display-only masking for demo workspaces ----
  function maskText(text) {
    if (!state.mask.active || !text) return text
    let out = state.mask.station ? text.split(state.mask.station).join('示范风电场') : text
    for (const [id, alias] of Object.entries(state.mask.map)) {
      const pattern = new RegExp('\\b' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g')
      out = out.replace(pattern, alias)
    }
    return out.replace(/\b24\.75\b/g, '已隐藏').replace(/\b109\.75\b/g, '已隐藏')
  }
  function applyMask() {
    if (!state.mask.active) return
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
        if (value) {
          const masked = maskText(value)
          if (masked !== value) el.setAttribute(attr, masked)
        }
      }
    }
  }
  function setupMask(workspace) {
    if (!workspace?.demo) {
      const name = workspace?.station || '示范风电场'
      const header = document.getElementById('stationHeader')
      const hero = document.getElementById('stationHero')
      if (header && workspace?.station) header.textContent = name
      if (hero && workspace?.station) hero.textContent = name
      return
    }
    state.mask.active = true
    state.mask.station = workspace.station || ''
    Object.keys(workspace.turbines || {}).sort().forEach((id, i) => {
      state.mask.map[id] = '机组' + String(i + 1).padStart(2, '0')
    })
    applyMask()
    new MutationObserver(() => {
      if (state.mask.scheduled) return
      state.mask.scheduled = true
      setTimeout(() => { state.mask.scheduled = false; applyMask() }, 30)
    }).observe(document.body, {childList:true, subtree:true, characterData:true})
  }

  function models() { return state.catalog?.models?.[state.task]?.models || [] }
  function selected() { return models().find(m => m.id === state.model) || models().find(m => m.role === 'champion') || models()[0] || null }
  function portableFor() {
    return state.catalog?.portable?.[state.task] || state.catalog?.models?.[state.task]?.models?.find(m => m.role === 'champion') || {}
  }
  function inputFor() { return state.catalog?.inputs?.[state.task] || {} }
  function recFor() { return state.catalog?.recommendations?.[state.task] || null }

  function decision(model) {
    if (!model) return {degraded:true, reason:'模型目录未加载'}
    const p = portableFor(), live = p.live_issue || null
    if (model.role === 'fallback') return {degraded:true, reason:'轻量后备：缺少主力可携带权重或输入时可用，不输出历史概率'}
    if (model.role !== 'champion') return {degraded:true, reason:'对照/基线算法仅用于验证回放，不参与在线主力推理'}
    if (live && live.target_day === state.targetDay) {
      return {degraded:false, simulated_live:true,
        reason:'模拟实时起报切片校验通过（历史逐机SCADA+NWP，无未来实测，未来 24 步），无需训练库/数据库'}
    }
    if (p.available && p.target_day === (state.targetDay || p.target_day)) {
      return {degraded:false, reason:'可携带权重、变换与固定验证输入切片校验通过，无需训练库/数据库'}
    }
    return {degraded:true, reason:p.available ? `可携带制品仅覆盖 ${p.target_day || '未知日期'}` : (p.reason || '尚未导出可携带权重/变换制品')}
  }

  function confidenceText(cal) {
    if (!cal) return '—'
    if (cal.probability == null) return cal.note || '样本不足，不输出概率'
    return `${(cal.probability * 100).toFixed(1)}%（${cal.hits}/${cal.days} 日）`
  }

  function render() {
    if (state.mask.active) setTimeout(applyMask, 0)
    panel.hidden = false
    const model = selected()
    const p = portableFor()
    const live = p.live_issue || null
    const liveMode = Boolean(state.task === 'ultra_short' && state.liveMode && live)
    const input = inputFor()
    const rec = recFor()
    const cal = model?.calibration
    let fallbackDay = '—'
    if (input.data_time?.validation_end_exclusive) {
      const d = new Date(input.data_time.validation_end_exclusive + 'T00:00:00Z')
      d.setUTCDate(d.getUTCDate() - 1)
      fallbackDay = d.toISOString().slice(0, 10)
    }
    const targetDay = liveMode ? live.target_day
      : (model?.portable_target_day || p.target_day || state.targetDay || fallbackDay)
    state.targetDay = targetDay
    const dec = decision(model)
    const canRun = model?.role === 'champion' && p.available
      && (p.target_day === targetDay || (live && live.target_day === targetDay))
    const result = state.results[state.task]
    const taskModels = models()
    panel.innerHTML = `
      <div class="ci-head">
        <h2>主力模型与可信度 <small class="sub">原位增强 · 不改变原版工作流</small></h2>
        <span class="ci-tag ${dec.degraded ? 'warn' : 'ok'}">${dec.degraded ? '降级/后备' : (result && (result.mode === 'portable_db_free_simulated_live_issue' || result.issue_at) ? '模拟实时起报完成' : liveMode ? '模拟实时起报就绪' : '可携带主力就绪')}</span>
        <span class="ci-tag">原生 10 分钟研究代理</span>
        <span class="ci-tag">历史与实时分离</span>
      </div>
      <div class="ci-grid">
        <div class="ci-card">
          <h3>算法选择 · 当前任务</h3>
          <div class="ci-row" id="ciTasks">
            ${Object.entries(tasks).map(([k, v]) => `<button type="button" class="ci-chip ${k === state.task ? 'on' : ''}" data-task="${k}">${v.label}</button>`).join('')}
          </div>
          <div class="ci-row" id="ciModels" style="margin-top:7px">
            ${taskModels.map(m => `<button type="button" class="ci-chip ${m.id === model?.id ? 'on' : ''}" data-model="${esc(m.id)}">${esc(m.name)} · ${role[m.role] || m.role}${m.available === false ? ' · 不可用' : ''}</button>`).join('')}
          </div>
          <div class="ci-kv"><span>当前选择</span><b>${esc(model?.name || '—')}</b></div>
          <div class="ci-kv"><span>面板实际采用</span><b>${result ? ((result.mode === 'portable_db_free_simulated_live_issue' || result.issue_at) ? '模拟实时起报（历史SCADA+NWP，无未来实测）' : '可携带主力推理（无训练库/数据库）') : (dec.degraded ? '降级：原软件后备/历史' : liveMode ? '模拟实时起报就绪（尚未运行）' : '可携带主力就绪（尚未运行）')}</b></div>
          <div class="ci-kv"><span>状态原因</span><b class="${dec.degraded ? 'ci-warn' : 'ci-ok'}">${esc(dec.reason)}</b></div>
        </div>
        <div class="ci-card">
          <h3>可信度与推荐 · 独立校准</h3>
          <div class="ci-kv"><span>历史达标频率</span><b>${esc(confidenceText(cal))}</b></div>
          <div class="ci-kv"><span>校准依据</span><b>${esc(cal?.basis || '—')}</b></div>
          <div class="ci-kv"><span>推荐前向</span><b>${rec ? (rec.delta_vs_champion == null ? '样本不足' : fmt(rec.delta_vs_champion * 100, 2) + ' pp · ' + rec.same_sample_days + ' 日') : '—'}</b></div>
          <div class="ci-kv"><span>阈值口径</span><b>${model ? Math.round((model.threshold || 0) * 100) + '% 研究代理' : '—'}</b></div>
          <p class="ci-note">${esc(rec?.warning || '历史验证代理不代表本次正确概率；前向未超过固定主力时不自动切换。')}</p>
        </div>
        <div class="ci-card">
          <h3>验证输入与实时采集</h3>
          ${live ? `<div class="ci-row" style="margin-bottom:6px">
            <button type="button" class="ci-chip ${!liveMode ? 'on' : ''}" id="ciFixedMode">固定验证日 ${esc(p.target_day)}</button>
            <button type="button" class="ci-chip ${liveMode ? 'on' : ''}" id="ciLiveMode">模拟实时起报 ${esc(String(live.target_day).slice(5))} ${esc(String(live.issue_at).slice(11))}（24步）</button>
          </div>` : ''}
          <div class="ci-kv"><span>${liveMode ? '模拟起报时间' : '验证目标日'}</span><b>${esc(liveMode ? live.issue_at + ' · 目标 ' + targetDay : targetDay)}</b></div>
          <div class="ci-kv"><span>${liveMode ? '模拟实时起报切片' : '固定验证切片'}</span><b class="${canRun ? 'ci-ok' : 'ci-warn'}">${liveMode ? (canRun ? '就绪（历史SCADA+NWP，无未来实测 · 未来24步）' : '未导出 / 不可用') : (p.available && p.target_day === targetDay ? '就绪（固定历史验证）' : '未导出 / 不可用')}</b></div>
          <div class="ci-kv"><span>当前实时采集 D+1</span><b>${esc(input.nwp_sync?.target_day ? input.nwp_sync.target_day + ' · ' + (input.nwp_sync.ok ? '七源齐备' : '未齐备') + ' · 未接入实时特征切片' : '未发现七源账本')}</b></div>
          <p class="ci-note">${liveMode ? '模拟实时起报用历史逐机 SCADA+NWP 按真实起报时刻构建因果输入，起报后实测/参考置空；无现场实时 SCADA，不等同生产实时预测。' : dec.degraded ? '当前展示原软件模型/历史回放；不把验证复跑或后备试算宣称为可携带实时主力预测。' : '固定历史验证切片不等同于实时预测，不读取未来实测标签；新日期需接入实时逐机 SCADA 与气象切片。'}</p>
          <div class="ci-actions">
            <button type="button" class="primary" id="ciRun" ${canRun ? '' : 'disabled'}>${model?.role === 'champion' ? (liveMode ? '运行模拟实时起报推理（24步）' : '运行可携带主力推理') : '选择主力模型后可运行'}</button>
            ${result ? `<span class="ci-tag ok">${result.mode === 'portable_db_free_simulated_live_issue' ? '已运行模拟起报 · 未来24步 · ' : '已运行 · '}最大差 ${fmt(result.comparison?.max_abs_diff_kw, 4)} kW</span>` : ''}
          </div>
          ${state.notice ? `<div class="ci-job">${esc(state.notice)}</div>` : ''}
          ${state.job ? `<div class="ci-job">任务 ${esc(state.job.state)}${state.job.comparison ? ' · ' + state.job.comparison.samples + ' 点' : ''}${state.job.error ? ' · ' + esc(state.job.error) : ''}</div>` : ''}
          ${state.error ? `<div class="ci-error" role="alert">${esc(state.error)}</div>` : ''}
        </div>
      </div>`
    panel.querySelectorAll('#ciTasks button').forEach(button => {
      button.onclick = () => {
        state.task = button.dataset.task
        state.model = ''
        state.error = ''
        state.notice = ''
        state.targetDay = ''
        state.liveMode = false
        render()
      }
    })
    panel.querySelectorAll('#ciModels button').forEach(button => {
      button.onclick = () => { state.model = button.dataset.model; state.error = ''; render() }
    })
    const liveChip = document.getElementById('ciLiveMode')
    if (liveChip) liveChip.onclick = () => {
      state.liveMode = true; state.targetDay = p.live_issue.target_day; state.error = ''; state.notice = ''; render()
    }
    const fixedChip = document.getElementById('ciFixedMode')
    if (fixedChip) fixedChip.onclick = () => {
      state.liveMode = false; state.targetDay = p.target_day || ''; state.error = ''; state.notice = ''; render()
    }
    const run = document.getElementById('ciRun')
    if (run) run.onclick = startInfer
  }

  async function startInfer() {
    const model = selected(), p = portableFor(), live = p.live_issue || null
    const liveReady = Boolean(live && live.target_day === state.targetDay)
    if (!model || model.role !== 'champion' || !p.available
        || (p.target_day !== state.targetDay && !liveReady)) {
      state.error = '当前选择不是已就绪的可携带主力模型'
      render(); return
    }
    state.error = ''
    state.notice = '正在提交可携带主力推理任务（无训练库/数据库）…'
    render()
    try {
      state.job = await call({action:'champion_infer', task:state.task, target_day:state.targetDay})
      state.notice = '推理任务已启动，正在后台校验固定验证输入切片…'
      poll()
    } catch (e) { state.error = e.message; state.notice = '' }
    render()
  }

  function poll(delay = 60) {
    clearTimeout(state.timer)
    if (!state.job?.job_id) return
    state.timer = setTimeout(async () => {
      let retry = false
      try {
        state.job = await call({action:'champion_job', job_id:state.job.job_id})
        if (state.job.state === 'done') {
          state.notice = '可携带模型推理完成。'
          const result = state.job.result || {}
          state.results[state.task] = {
            comparison: state.job.comparison || result.comparison || null,
            target_day: result.target_day || state.targetDay,
            mode: result.mode || (state.job.comparison || {}).mode || null,
            issue_at: result.issue_at || (state.job.comparison || {}).issue_at || null,
          }
        } else if (state.job.state === 'error') {
          state.error = state.job.error || '推理失败'; state.notice = ''
        } else retry = true
      } catch (e) { state.error = e.message; state.notice = '' }
      render()
      if (retry) poll(Math.min(300, Math.max(100, Math.round(delay * 1.5))))
    }, delay)
  }

  async function init() {
    try {
      state.workspace = await fetch('/api/workspace').then(r => r.json())
      setupMask(state.workspace)
    } catch {}
    try {
      state.catalog = await call({action:'champions'})
      state.error = ''
    } catch (e) { state.error = e.message }
    render()
  }
  init()
})()
