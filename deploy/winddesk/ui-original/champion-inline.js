/* Original-style WindDesk 1.5 in-place additions: algorithm selection, trust,
 * recommendation, validation-input readiness and demo display masking.
 *
 * Rendering is isolated per submission context (task + model + target day +
 * fixed/simulated-live mode) and polls verify the submitted job_id, so delayed
 * responses cannot leak into another task, date or model panel. Demo masking
 * only visits mutated nodes instead of rescanning the whole document. */
(() => {
  const panel = document.getElementById('championInline')
  if (!panel) return
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
  const fmt = (v, d = 2) => v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v)) ? Number(v).toFixed(d) : '—'
  const tasks = {
    ultra_short: {label:'超短期', replay:'ultra', threshold:60},
    day_ahead: {label:'日前', replay:'day', threshold:60},
    medium_term: {label:'中期七日', replay:'medium', threshold:40},
  }
  const role = {champion:'主力', baseline:'基线', comparison:'对照', fallback:'后备'}
  const state = {
    task: 'ultra_short', model: '', catalog: null, workspace: null, liveMode: false,
    catalogError: '', contexts: new Map(), leadChoices: new Map(),
    mask: {active:false, station:'', map:{}, patterns:[], observer:null},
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

  // ---- display-only masking for demo workspaces (dirty-node processing) ----
  const MASK_ATTRS = ['title', 'aria-label', 'placeholder']
  const MASK_SELECTOR = '[title],[aria-label],[placeholder]'

  function maskText(text) {
    if (!state.mask.active || !text) return text
    let out = state.mask.station ? String(text).split(state.mask.station).join('示范风电场') : String(text)
    for (const [pattern, alias] of state.mask.patterns) out = out.replace(pattern, alias)
    return out.replace(/\b24\.75\b/g, '已隐藏').replace(/\b109\.75\b/g, '已隐藏')
  }

  function maskTextNode(node) {
    if (!state.mask.active || !node || node.nodeType !== 3) return
    const parent = node.parentElement
    if (!parent || ['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName)) return
    const masked = maskText(node.nodeValue)
    if (masked !== node.nodeValue) node.nodeValue = masked
  }

  function maskAttributes(el) {
    if (!state.mask.active || !el || el.nodeType !== 1) return
    for (const attr of MASK_ATTRS) {
      const value = el.getAttribute(attr)
      if (!value) continue
      const masked = maskText(value)
      if (masked !== value) el.setAttribute(attr, masked)
    }
  }

  // Walk only an added/rendered subtree, never the whole document body.
  function maskSubtree(node) {
    if (!state.mask.active || !node) return
    if (node.nodeType === 3) { maskTextNode(node); return }
    if (node.nodeType !== 1) return
    if (node.matches?.(MASK_SELECTOR)) maskAttributes(node)
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT)
    while (walker.nextNode()) maskTextNode(walker.currentNode)
    for (const el of node.querySelectorAll(MASK_SELECTOR)) maskAttributes(el)
  }

  function applyInitialMask() {
    if (!state.mask.active) return
    document.title = maskText(document.title)
    maskSubtree(document.body)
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
    state.mask.patterns = Object.entries(state.mask.map).map(([id, alias]) => [
      new RegExp('\\b' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g'), alias,
    ])
    applyInitialMask()
    state.mask.observer = new MutationObserver(records => {
      if (!state.mask.active) return
      for (const record of records) {
        if (record.type === 'characterData') {
          maskTextNode(record.target)
        } else if (record.type === 'attributes') {
          maskAttributes(record.target)
        } else if (record.type === 'childList') {
          for (const node of record.addedNodes) maskSubtree(node)
        }
      }
    })
    state.mask.observer.observe(document.body, {
      childList: true, subtree: true, characterData: true,
      attributes: true, attributeFilter: MASK_ATTRS,
    })
  }

  function models() { return state.catalog?.models?.[state.task]?.models || [] }
  function selected() { return models().find(m => m.id === state.model) || models().find(m => m.role === 'champion') || models()[0] || null }
  function portableFor() {
    return state.catalog?.portable?.[state.task] || state.catalog?.models?.[state.task]?.models?.find(m => m.role === 'champion') || {}
  }
  function inputFor() { return state.catalog?.inputs?.[state.task] || {} }
  function recFor() { return state.catalog?.recommendations?.[state.task] || null }

  function contextFor() {
    const model = selected()
    const p = portableFor()
    const live = p.live_issue || null
    const liveMode = Boolean(state.task === 'ultra_short' && state.liveMode && live)
    const input = inputFor()
    let fallbackDay = '—'
    if (input.data_time?.validation_end_exclusive) {
      const d = new Date(input.data_time.validation_end_exclusive + 'T00:00:00Z')
      d.setUTCDate(d.getUTCDate() - 1)
      fallbackDay = d.toISOString().slice(0, 10)
    }
    const targetDay = liveMode ? live.target_day
      : (model?.portable_target_day || p.target_day || fallbackDay)
    const modelId = model?.id || ''
    const key = [state.task, modelId, targetDay || '', liveMode ? 'live' : 'fixed'].join('|')
    return {
      key, task: state.task, model, modelId, p, live, liveMode, input,
      targetDay, rec: recFor(),
    }
  }

  function decision(ctx) {
    const {model, p, live, liveMode, targetDay} = ctx
    if (!model) return {degraded:true, reason:'模型目录未加载'}
    if (model.role === 'fallback') return {degraded:true, reason:'轻量后备：缺少主力可携带权重或输入时可用，不输出历史概率'}
    if (model.role !== 'champion') return {degraded:true, reason:'对照/基线算法仅用于验证回放，不参与在线主力推理'}
    if (liveMode && live && live.target_day === targetDay) {
      return {degraded:false, simulated_live:true,
        reason:'模拟实时起报切片校验通过（历史逐机SCADA+NWP，无未来实测，未来 24 步），无需训练库/数据库'}
    }
    if (p.available && p.target_day === targetDay) {
      return {degraded:false, reason:'可携带权重、变换与固定验证输入切片校验通过，无需训练库/数据库'}
    }
    return {degraded:true, reason:p.available ? `可携带制品仅覆盖 ${p.target_day || '未知日期'}` : (p.reason || '尚未导出可携带权重/变换制品')}
  }

  function confidenceText(cal) {
    if (!cal) return '—'
    if (cal.probability == null) return cal.note || '样本不足，不输出概率'
    return `${(cal.probability * 100).toFixed(1)}%（${cal.hits}/${cal.days} 日）`
  }

  function referenceDiffText(result) {
    const shown = fmt(result?.comparison?.max_abs_diff_kw, 4)
    return shown === '—' ? '导出时验证最大差 —' : `导出时验证最大差 ${shown} kW`
  }

  function formatLeadLabel(task, value) {
    const number = Number(value)
    if (task === 'ultra_short') return `${number} 分钟`
    if (task === 'medium_term' || task === 'day_ahead') return `D+${number}`
    return String(number)
  }

  function leadUnitTitle(task) {
    return task === 'ultra_short' ? '提前量' : '提前日'
  }

  function stepHoursFromSeries(series) {
    const hours = series?.step_hours
    if (hours !== null && hours !== undefined && hours !== '' && Number.isFinite(Number(hours)) && Number(hours) > 0) {
      return Number(hours)
    }
    const minutes = series?.step_minutes
    if (minutes !== null && minutes !== undefined && minutes !== '' && Number.isFinite(Number(minutes)) && Number(minutes) > 0) {
      return Number(minutes) / 60
    }
    return null
  }

  function energyFromSeries(series, values) {
    const stepHours = stepHoursFromSeries(series)
    if (stepHours === null) return null
    const finite = values.filter(value => value !== null && Number.isFinite(value))
    if (!finite.length) return null
    return finite.reduce((sum, value) => sum + value, 0) * stepHours
  }

  function renderCurve(ctx, result) {
    if (!result) return ''
    const liveResult = result.mode === 'portable_db_free_simulated_live_issue' || Boolean(result.issue_at)
    const map = result.series_by_lead && typeof result.series_by_lead === 'object' ? result.series_by_lead : {}
    const keys = Object.keys(map).sort((a, b) => Number(a) - Number(b))
    let series = result.series || null
    let leadControl = ''
    if (liveResult) {
      series = result.series || series
      const steps = result.live_steps ?? (series?.labels?.length || 24)
      leadControl = `<span class="ci-leadnote">模拟单次起报 · 保留 ${esc(steps)} 步（不按提前量拆分）</span>`
    } else if (keys.length) {
      const remembered = state.leadChoices.get(ctx.key)
      const fallback = result.default_lead ?? result.series?.lead_days ?? result.series?.lead_minutes ?? result.series?.lead ?? keys[0]
      const preferred = remembered !== undefined && keys.includes(String(remembered))
        ? String(remembered) : String(fallback)
      const chosen = keys.includes(preferred) ? preferred : keys[0]
      series = map[chosen] || series
      if (keys.length > 1) {
        leadControl = `<label class="ci-lead">${esc(leadUnitTitle(ctx.task))}<select id="ciLead" aria-label="可携带推理提前量">` +
          keys.map(key => `<option value="${esc(key)}" ${key === chosen ? 'selected' : ''}>${esc(formatLeadLabel(ctx.task, key))}</option>`).join('') +
          '</select></label>'
      } else {
        leadControl = `<span class="ci-leadnote">${esc(leadUnitTitle(ctx.task))} ${esc(formatLeadLabel(ctx.task, keys[0]))}</span>`
      }
    }
    const labels = Array.isArray(series?.labels) ? series.labels : []
    const values = (Array.isArray(series?.values_mw) ? series.values_mw : [])
      .map(value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)) ? Number(value) : null)
    const finite = values.filter(value => value !== null)
    if (!labels.length || !finite.length) return ''
    const low = Math.min(0, ...finite)
    const high = Math.max(1e-9, ...finite) * 1.06
    const W = 1000, H = 170, left = 48, right = 16, top = 14, bottom = 26
    const span = Math.max(1e-9, high - low)
    const x = index => left + (W - left - right) * (labels.length <= 1 ? 0 : index / (labels.length - 1))
    const y = value => top + (H - top - bottom) * (1 - (value - low) / span)
    const points = values.map((value, index) => value === null ? null : `${x(index).toFixed(1)},${y(value).toFixed(1)}`)
      .filter(Boolean).join(' ')
    const energy = energyFromSeries(series, finite)
    const peak = Math.max(...finite)
    return `<div class="ci-curve" aria-label="可携带推理曲线">
      <div class="ci-curve-head"><b>${liveResult ? '模拟实时起报曲线' : '可携带推理曲线'}</b>${leadControl}<span class="ci-leadnote">峰值 ${fmt(peak, 2)} MW · 电量 ${fmt(energy, 1)} MWh · ${labels.length} 点</span></div>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="可携带推理曲线 ${labels.length} 点">
        <path d="M${left} ${top}H${W - right}M${left} ${H - bottom}H${W - right}" stroke="currentColor" opacity=".16" fill="none"/>
        <text x="${left - 8}" y="${top + 4}" text-anchor="end">${fmt(high, 1)}</text>
        <text x="${left - 8}" y="${H - bottom + 4}" text-anchor="end">${fmt(low, 1)}</text>
        <text x="${left}" y="${H - 7}">${esc(labels[0])}</text>
        <text x="${W - right}" y="${H - 7}" text-anchor="end">${esc(labels.at(-1))}</text>
        <polyline fill="none" stroke="var(--accent, #1561ce)" stroke-width="2.4" stroke-linejoin="round" points="${points}"/>
      </svg>
    </div>`
  }

  function render() {
    panel.hidden = false
    const ctx = contextFor()
    const {model, p, live, liveMode, input, targetDay, rec} = ctx
    const cal = model?.calibration
    const dec = decision(ctx)
    const canRun = model?.role === 'champion' && p.available
      && (p.target_day === targetDay || (live && live.target_day === targetDay))
    // Only the submission matching the currently displayed context is shown.
    const submission = state.contexts.get(ctx.key)
    const result = submission?.result || null
    const job = submission?.job || null
    const notice = submission?.notice || ''
    const error = submission?.error || state.catalogError || ''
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
            ${result ? `<span class="ci-tag ok">${result.mode === 'portable_db_free_simulated_live_issue' ? '已运行模拟起报 · 未来24步 · ' : '已运行 · '}${esc(referenceDiffText(result))}</span>` : ''}
          </div>
          ${notice ? `<div class="ci-job">${esc(notice)}</div>` : ''}
          ${job ? `<div class="ci-job">任务 ${esc(job.state)}${job.comparison ? ' · ' + job.comparison.samples + ' 点' : ''}${job.error ? ' · ' + esc(job.error) : ''}</div>` : ''}
          ${error ? `<div class="ci-error" role="alert">${esc(error)}</div>` : ''}
          <p class="ci-note">“导出时验证最大差”来自导出制品参考值，不是本次推理的独立实测；缺值显示 —。</p>
        </div>
      </div>${renderCurve(ctx, result)}`
    panel.querySelectorAll('#ciTasks button').forEach(button => {
      button.onclick = () => {
        state.task = button.dataset.task
        state.model = ''
        state.liveMode = false
        render()
      }
    })
    panel.querySelectorAll('#ciModels button').forEach(button => {
      button.onclick = () => { state.model = button.dataset.model; render() }
    })
    const liveChip = document.getElementById('ciLiveMode')
    if (liveChip) liveChip.onclick = () => { state.liveMode = true; render() }
    const fixedChip = document.getElementById('ciFixedMode')
    if (fixedChip) fixedChip.onclick = () => { state.liveMode = false; render() }
    const run = document.getElementById('ciRun')
    if (run) run.onclick = startInfer
    const leadSelect = document.getElementById('ciLead')
    if (leadSelect) leadSelect.onchange = () => {
      state.leadChoices.set(ctx.key, leadSelect.value)
      render()
    }
  }

  async function startInfer() {
    const ctx = contextFor()
    const {model, p, live} = ctx
    const liveReady = Boolean(live && ctx.liveMode && live.target_day === ctx.targetDay)
    const canRun = Boolean(model && model.role === 'champion' && p.available
      && (p.target_day === ctx.targetDay || liveReady))
    const previous = state.contexts.get(ctx.key)
    if (!canRun) {
      if (previous?.timer) clearTimeout(previous.timer)
      state.contexts.set(ctx.key, {
        ...(previous || {}), key: ctx.key, task: ctx.task, modelId: ctx.modelId,
        targetDay: ctx.targetDay, liveMode: ctx.liveMode,
        jobId: null, job: null, timer: null, result: previous?.result || null,
        notice: '', error: '当前选择不是已就绪的可携带主力模型',
      })
      render()
      return
    }
    if (previous?.timer) clearTimeout(previous.timer)
    const submission = {
      key: ctx.key, task: ctx.task, modelId: ctx.modelId,
      targetDay: ctx.targetDay, liveMode: ctx.liveMode,
      jobId: null, job: null, timer: null, result: null,
      notice: '正在提交可携带主力推理任务（无训练库/数据库）…', error: '',
    }
    state.contexts.set(ctx.key, submission)
    render()
    try {
      const started = await call({action:'champion_infer', task:ctx.task, target_day:ctx.targetDay})
      if (state.contexts.get(ctx.key) !== submission) return
      if (!started?.job_id) throw Error('本地服务未返回推理任务编号')
      submission.jobId = started.job_id
      submission.job = started
      submission.notice = '推理任务已启动，正在后台校验固定验证输入切片…'
      render()
      poll(submission, 60)
    } catch (e) {
      if (state.contexts.get(ctx.key) !== submission) return
      submission.error = e.message
      submission.notice = ''
      render()
    }
  }

  function poll(submission, delay = 60) {
    if (state.contexts.get(submission.key) !== submission || !submission.jobId) return
    submission.timer = setTimeout(async () => {
      submission.timer = null
      if (state.contexts.get(submission.key) !== submission) return
      let retry = false
      try {
        const job = await call({action:'champion_job', job_id:submission.jobId})
        if (state.contexts.get(submission.key) !== submission) return
        if (!job || job.job_id !== submission.jobId) throw Error('推理任务编号不匹配')
        submission.job = job
        if (job.state === 'done') {
          submission.notice = '可携带模型推理完成。'
          const result = job.result || {}
          submission.result = {
            comparison: job.comparison || result.comparison || null,
            target_day: result.target_day || submission.targetDay,
            mode: result.mode || (job.comparison || {}).mode || null,
            issue_at: result.issue_at || (job.comparison || {}).issue_at || null,
            series: result.series || null,
            series_by_lead: result.series_by_lead && typeof result.series_by_lead === 'object' ? result.series_by_lead : {},
            leads: Array.isArray(result.leads) ? result.leads : [],
            default_lead: result.default_lead ?? null,
            live_steps: result.live_steps ?? null,
          }
        } else if (job.state === 'error') {
          submission.error = job.error || '推理失败'; submission.notice = ''
        } else retry = true
      } catch (e) {
        if (state.contexts.get(submission.key) !== submission) return
        submission.error = e.message; submission.notice = ''
      }
      render()
      if (retry) poll(submission, Math.min(300, Math.max(100, Math.round(delay * 1.5))))
    }, delay)
  }

  async function init() {
    try {
      state.workspace = await fetch('/api/workspace').then(r => r.json())
      setupMask(state.workspace)
    } catch {}
    try {
      state.catalog = await call({action:'champions'})
      state.catalogError = ''
    } catch (e) { state.catalogError = e.message }
    render()
  }
  init()
})()
