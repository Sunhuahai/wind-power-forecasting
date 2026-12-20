/* Original-style WindDesk 1.5 in-place additions: algorithm selection, trust,
 * recommendation, validation-input readiness and demo display masking.
 *
 * Shared helpers live in ui-shared/winddesk-shared.js and curve rendering lives
 * in champion-inline-curve.js so both UIs share one source of truth for step
 * energy, dirty-node masking, task context keys and race-isolated polling. */
(() => {
  const panel = document.getElementById('championInline')
  const S = window.WindDeskShared
  const curveView = window.WindDeskChampionCurve
  if (!panel || !S) return

  const {esc, fmt, DEFAULT_TASKS, ROLE_LABELS, taskMeta, referenceDiffText, confidenceText} = S
  const state = {
    task: 'ultra_short', model: '', catalog: null, workspace: null, liveMode: false,
    catalogError: '', contexts: new Map(), leadChoices: new Map(),
    mask: {active: false, station: '', map: {}, patterns: [], observer: null},
  }
  const masker = S.createDemoMasker(state.mask)
  const call = (params, timeout = 30000) => S.atlasApi(params, timeout, '本地推理任务等待超时')

  function setupMask(workspace) {
    if (!workspace?.demo) {
      const name = workspace?.station || '示范风电场'
      const header = document.getElementById('stationHeader')
      const hero = document.getElementById('stationHero')
      if (header && workspace?.station) header.textContent = name
      if (hero && workspace?.station) hero.textContent = name
      return
    }
    masker.setup(workspace)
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
    const targetDay = liveMode ? live.target_day : (model?.portable_target_day || p.target_day || fallbackDay)
    const modelId = model?.id || ''
    const key = S.contextKeyFor({task: state.task, modelId, targetDay, liveMode})
    return {key, task: state.task, model, modelId, p, live, liveMode, input, targetDay, rec: recFor()}
  }

  const jobs = S.createJobManager({
    contexts: state.contexts,
    api: call,
    onUpdate: render,
    runningNotice: '推理任务已启动，正在后台校验固定验证输入切片…',
  })

  function render() {
    panel.hidden = false
    const ctx = contextFor()
    const {model, p, live, liveMode, input, targetDay, rec} = ctx
    const cal = model?.calibration
    const dec = S.evaluateModelDecision({model, portable: p, live, liveMode, targetDay, input})
    const canRun = model?.role === 'champion' && p.available
      && (p.target_day === targetDay || (live && live.target_day === targetDay))
    const submission = state.contexts.get(ctx.key)
    const result = submission?.result || null
    const job = submission?.job || null
    const notice = submission?.notice || ''
    const error = submission?.error || state.catalogError || ''
    const taskModels = models()
    const resultIsLive = S.isLiveResult(result)
    panel.innerHTML = `
      <div class="ci-head">
        <h2>主力模型与可信度 <small class="sub">原位增强 · 不改变原版工作流</small></h2>
        <span class="ci-tag ${dec.degraded ? 'warn' : 'ok'}">${dec.degraded ? '降级/后备' : (resultIsLive ? '模拟实时起报完成' : liveMode ? '模拟实时起报就绪' : '可携带主力就绪')}</span>
        <span class="ci-tag">原生 10 分钟研究代理</span>
        <span class="ci-tag">历史与实时分离</span>
      </div>
      <div class="ci-grid">
        <div class="ci-card">
          <h3>算法选择 · 当前任务</h3>
          <div class="ci-row" id="ciTasks">
            ${Object.keys(DEFAULT_TASKS).map(k => `<button type="button" class="ci-chip ${k === state.task ? 'on' : ''}" data-task="${k}">${esc(taskMeta(k, state.catalog).label)}</button>`).join('')}
          </div>
          <div class="ci-row" id="ciModels" style="margin-top:7px">
            ${taskModels.map(m => `<button type="button" class="ci-chip ${m.id === model?.id ? 'on' : ''}" data-model="${esc(m.id)}">${esc(m.name)} · ${ROLE_LABELS[m.role] || m.role}${m.available === false ? ' · 不可用' : ''}</button>`).join('')}
          </div>
          <div class="ci-kv"><span>当前选择</span><b>${esc(model?.name || '—')}</b></div>
          <div class="ci-kv"><span>面板实际采用</span><b>${result ? (resultIsLive ? '模拟实时起报（历史SCADA+NWP，无未来实测）' : '可携带主力推理（无训练库/数据库）') : (dec.degraded ? '降级：原软件后备/历史' : liveMode ? '模拟实时起报就绪（尚未运行）' : '可携带主力就绪（尚未运行）')}</b></div>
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
      </div>${curveView ? curveView.renderCurve(ctx, result, state.leadChoices) : ''}`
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
    if (!canRun) {
      jobs.fail(ctx.key, {
        task: ctx.task, modelId: ctx.modelId, targetDay: ctx.targetDay, liveMode: ctx.liveMode,
        message: '当前选择不是已就绪的可携带主力模型', keepResult: true,
      })
      return
    }
    await jobs.submit(ctx)
  }

  async function init() {
    try {
      state.workspace = await fetch('/api/workspace').then(r => r.json())
      setupMask(state.workspace)
    } catch {}
    try {
      state.catalog = await call({action: 'champions'})
      state.catalogError = ''
    } catch (e) { state.catalogError = e.message }
    render()
  }
  init()
})()
