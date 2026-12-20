/* Shared WindDesk client helpers used by both the classic/full-console
 * champion panel (champion-inline.js) and the three-column cockpit view
 * (atlas-cockpit-app.js).
 *
 * Single source of truth for:
 * - formatting & basic series math
 * - task/role/lead metadata (catalog-driven with safe defaults)
 * - explicit-step energy integration (10 min = 1/6 h, hourly = 1 h, unknown = null)
 * - dirty-node demo masking (precompiled patterns, no periodic full-page walks)
 * - /api/atlas POST client with timeout
 * - task context keys, model readiness decisions, result/lead view resolution
 * - race-isolated submission & job polling manager
 */
(() => {
  'use strict'

  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => (
    {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]
  ))
  const fmt = (v, d = 2) => (
    v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v))
      ? Number(v).toFixed(d)
      : '—'
  )
  const sum = values => values.reduce((a, b) => a + Number(b || 0), 0)
  const mean = values => values.length ? sum(values) / values.length : 0
  const pad2 = n => String(n).padStart(2, '0')
  const hour = h => pad2(((Number(h) % 24) + 24) % 24) + ':00'

  const DEFAULT_TASKS = {
    ultra_short: {label: '超短期', replayTask: 'ultra', threshold: 60, defaultLead: 60, leadUnit: 'minute'},
    day_ahead: {label: '日前', replayTask: 'day', threshold: 60, defaultLead: 1, leadUnit: 'day'},
    medium_term: {label: '中期七日', replayTask: 'medium', threshold: 40, defaultLead: 4, leadUnit: 'day'},
  }
  const ROLE_LABELS = {champion: '主力', baseline: '基线', comparison: '对照', fallback: '后备'}
  const DEFAULT_CURVE_NAMES = {
    V7: '空间风场网络', V38: '多源时序融合', V33: '分时效加权融合',
    V6: '集合风场融合', V2: '历史功率对照', V40: '时序注意力对照',
  }
  const DEFAULT_CURVE_COLORS = {
    actual: '#FFFFFF', V38: '#38BDF8', V7: '#38BDF8', V33: '#38BDF8',
    V6: '#94A3B8', V40: '#F59E0B', V2: '#598DC4',
  }

  function taskMeta(taskId, catalog) {
    const base = DEFAULT_TASKS[taskId] || DEFAULT_TASKS.day_ahead
    const dynamic = catalog?.models?.[taskId]
    if (!dynamic) return base
    return {
      ...base,
      label: dynamic.ui_label || base.label,
      replayTask: dynamic.replay_task || base.replayTask,
      leadUnit: dynamic.lead_unit || base.leadUnit,
    }
  }

  function formatLeadLabel(task, value) {
    const number = Number(value)
    if (task === 'ultra_short') return number + ' 分钟'
    if (task === 'medium_term' || task === 'day_ahead') return 'D+' + number
    return String(number)
  }

  function leadUnitTitle(task) {
    return task === 'ultra_short' ? '提前量' : '提前日'
  }

  function curveLabel(key, catalog) {
    const names = catalog?.curve_names
    return (names && names[key]) || DEFAULT_CURVE_NAMES[key] || key
  }

  function curveColor(key, fallbackIndex = 0) {
    return DEFAULT_CURVE_COLORS[key] || (fallbackIndex ? '#F59E0B' : '#38BDF8')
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
    const finite = (values || [])
      .filter(value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)))
      .map(Number)
    if (!finite.length) return null
    return finite.reduce((acc, value) => acc + value, 0) * stepHours
  }

  function referenceDiffText(result) {
    const value = result?.comparison?.max_abs_diff_kw
    return value === null || value === undefined || value === '' || !Number.isFinite(Number(value))
      ? '导出时验证最大差 —'
      : '导出时验证最大差 ' + Number(value).toFixed(4) + ' kW'
  }

  function confidenceText(cal, {longUnit = false} = {}) {
    if (!cal) return '—'
    if (cal.probability == null) return cal.note || '样本不足，不输出概率'
    const unit = longUnit ? '个完整日' : '日'
    return `${(cal.probability * 100).toFixed(1)}%（${cal.hits}/${cal.days} ${unit}）`
  }

  async function atlasApi(params, timeout = 30000, timeoutMessage = '本地推理任务等待超时') {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeout)
    try {
      const response = await fetch('/api/atlas', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(params),
        signal: controller.signal,
      })
      if (!response.ok) throw Error('本地 WindDesk 服务不可用')
      const result = await response.json()
      if (result?.error) throw Error(result.error)
      return result
    } catch (e) {
      throw Error(e.name === 'AbortError' ? timeoutMessage : e.message)
    } finally {
      clearTimeout(timer)
    }
  }

  // ---- Display-only dirty-node demo masking ----
  const MASK_ATTRS = ['title', 'aria-label', 'placeholder']
  const MASK_SELECTOR = '[title],[aria-label],[placeholder]'

  function createDemoMasker(maskState) {
    const state = maskState || {active: false, station: '', map: {}, patterns: [], observer: null}

    function maskText(text) {
      if (!state.active || !text) return text
      let out = state.station ? String(text).split(state.station).join('示范风电场') : String(text)
      for (const [pattern, alias] of state.patterns || []) out = out.replace(pattern, alias)
      return out.replace(/\b24\.75\b/g, '已隐藏').replace(/\b109\.75\b/g, '已隐藏')
    }

    function maskTextNode(node) {
      if (!state.active || !node || node.nodeType !== 3) return
      const parent = node.parentElement
      if (!parent || ['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName)) return
      const masked = maskText(node.nodeValue)
      if (masked !== node.nodeValue) node.nodeValue = masked
    }

    function maskAttributes(el) {
      if (!state.active || !el || el.nodeType !== 1) return
      for (const attr of MASK_ATTRS) {
        const value = el.getAttribute(attr)
        if (!value) continue
        const masked = maskText(value)
        if (masked !== value) el.setAttribute(attr, masked)
      }
    }

    function maskSubtree(node) {
      if (!state.active || !node) return
      if (node.nodeType === 3) { maskTextNode(node); return }
      if (node.nodeType !== 1) return
      if (node.matches?.(MASK_SELECTOR)) maskAttributes(node)
      const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT)
      while (walker.nextNode()) maskTextNode(walker.currentNode)
      for (const el of node.querySelectorAll(MASK_SELECTOR)) maskAttributes(el)
    }

    function applyInitial() {
      if (!state.active) return
      document.title = maskText(document.title)
      maskSubtree(document.body)
    }

    function setup(workspace) {
      if (!workspace?.demo) return false
      state.active = true
      state.station = workspace.station || ''
      const map = {}
      Object.keys(workspace.turbines || {}).sort().forEach((id, i) => {
        map[id] = '机组' + pad2(i + 1)
      })
      state.map = map
      state.patterns = Object.entries(map).map(([id, alias]) => [
        new RegExp('\\b' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g'), alias,
      ])
      applyInitial()
      if (!state.observer) {
        state.observer = new MutationObserver(records => {
          if (!state.active) return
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
        state.observer.observe(document.body, {
          childList: true, subtree: true, characterData: true,
          attributes: true, attributeFilter: MASK_ATTRS,
        })
      }
      return true
    }

    return {state, maskText, maskTextNode, maskAttributes, maskSubtree, applyInitial, setup}
  }

  // ---- Shared task context, readiness, and race-isolated jobs ----
  function contextKeyFor({task, modelId, targetDay, liveMode}) {
    return [task || '', modelId || '', targetDay || '', liveMode ? 'live' : 'fixed'].join('|')
  }

  function isLiveResult(result) {
    return Boolean(result && (result.mode === 'portable_db_free_simulated_live_issue' || result.issue_at))
  }

  function resolveResultView(submission, key, leadChoices) {
    const result = submission?.result || null
    if (!result) return null
    const live = isLiveResult(result)
    const map = result.series_by_lead && typeof result.series_by_lead === 'object' ? result.series_by_lead : {}
    const keys = Object.keys(map).sort((a, b) => Number(a) - Number(b))
    if (live) {
      return {
        result,
        series: result.series || null,
        live: true,
        leadKeys: [],
        chosenLead: '',
        liveSteps: result.live_steps ?? (result.series?.labels?.length ?? null),
      }
    }
    if (keys.length) {
      const remembered = leadChoices?.get(key)
      const fallback = result.default_lead ?? result.series?.lead_days ?? result.series?.lead_minutes ?? result.series?.lead ?? keys[0]
      let chosen = remembered !== undefined && keys.includes(String(remembered)) ? String(remembered) : String(fallback)
      if (!keys.includes(chosen)) chosen = keys[0]
      return {
        result,
        series: map[chosen] || result.series || null,
        live: false,
        leadKeys: keys,
        chosenLead: chosen,
        liveSteps: null,
      }
    }
    return {result, series: result.series || null, live: false, leadKeys: [], chosenLead: '', liveSteps: null}
  }

  function evaluateModelDecision({model, portable, live, liveMode, targetDay, input, requireModelAvailable = false}) {
    if (!model) return {name: '未配置', degraded: true, reason: '模型目录未加载'}
    if (model.role === 'fallback') {
      return {
        name: model.name, degraded: true,
        reason: '轻量后备：缺少主力可携带权重或输入时可用，不输出历史概率',
      }
    }
    if (model.role !== 'champion') {
      return {
        name: model.name, degraded: true,
        reason: '对照/基线算法仅用于验证回放，不参与在线主力推理',
      }
    }
    const modelOk = !requireModelAvailable || Boolean(model.available)
    if (modelOk && liveMode && live && live.target_day === targetDay) {
      return {
        name: model.name, degraded: false, portable_ready: true, simulated_live: true,
        reason: '模拟实时起报切片校验通过（历史逐机SCADA+NWP，无未来实测，未来 24 步），无需训练库/数据库',
      }
    }
    if (modelOk && portable?.available && portable.target_day === targetDay) {
      return {
        name: model.name, degraded: false, portable_ready: true,
        reason: '可携带权重、变换与固定验证输入切片校验通过，无需训练库/数据库',
      }
    }
    const why = []
    if (!portable?.available) why.push(portable?.reason || '尚未导出可携带权重/变换制品')
    else if (portable.target_day !== targetDay) why.push(`可携带制品仅覆盖 ${portable.target_day || '未知日期'}`)
    const missing = input?.missing || []
    if (missing.length) why.push(...missing.slice(0, 2))
    return {name: model.name, degraded: true, reason: why.join('；') || '可携带制品未就绪'}
  }

  function normalizeCompletedResult(job, fallbackTargetDay) {
    const result = job?.result || {}
    const seriesByLead = result.series_by_lead && typeof result.series_by_lead === 'object'
      ? result.series_by_lead : {}
    const normalized = {
      comparison: job.comparison || result.comparison || null,
      target_day: result.target_day || fallbackTargetDay,
      mode: result.mode || (job.comparison || {}).mode || null,
      issue_at: result.issue_at || (job.comparison || {}).issue_at || null,
      series: result.series || null,
      series_by_lead: seriesByLead,
      leads: Array.isArray(result.leads) ? result.leads : [],
      default_lead: result.default_lead ?? null,
      live_steps: result.live_steps ?? null,
      future_steps: result.future_steps || (job.comparison || {}).future_steps || null,
    }
    const keys = Object.keys(seriesByLead).sort((a, b) => Number(a) - Number(b))
    if (!normalized.series && keys.length) {
      const fallback = normalized.default_lead ?? keys[0]
      normalized.series = seriesByLead[String(fallback)] || seriesByLead[keys[0]]
    }
    return normalized
  }

  function createJobManager({contexts, api, onUpdate, initialDelay = 60, startNotice = '正在提交可携带主力推理任务（无需训练库/数据库）…', runningNotice = '推理任务已启动，正在后台加载固定验证输入切片与权重…'}) {
    function poll(submission, delay = initialDelay) {
      if (!submission || contexts.get(submission.key) !== submission || !submission.jobId) return
      submission.timer = setTimeout(async () => {
        submission.timer = null
        if (contexts.get(submission.key) !== submission) return
        let retry = false
        try {
          const job = await api({action: 'champion_job', job_id: submission.jobId})
          if (contexts.get(submission.key) !== submission) return
          if (!job || job.job_id !== submission.jobId) throw Error('推理任务编号不匹配')
          submission.job = job
          if (job.state === 'done') {
            submission.notice = '可携带模型推理完成。'
            submission.error = ''
            submission.result = normalizeCompletedResult(job, submission.targetDay)
          } else if (job.state === 'error') {
            submission.error = job.error || '推理失败'
            submission.notice = ''
          } else {
            retry = true
          }
        } catch (e) {
          if (contexts.get(submission.key) !== submission) return
          submission.error = e.message
          submission.notice = ''
        }
        onUpdate()
        if (retry) poll(submission, Math.min(300, Math.max(100, Math.round(delay * 1.5))))
      }, delay)
    }

    async function submit({key, task, modelId, targetDay, liveMode}) {
      const previous = contexts.get(key)
      if (previous?.timer) clearTimeout(previous.timer)
      const submission = {
        key, task, modelId, targetDay, liveMode: Boolean(liveMode),
        jobId: null, job: null, timer: null, result: null,
        notice: startNotice, error: '',
      }
      contexts.set(key, submission)
      onUpdate()
      try {
        const started = await api({action: 'champion_infer', task, target_day: targetDay})
        if (contexts.get(key) !== submission) return
        if (!started?.job_id) throw Error('本地服务未返回推理任务编号')
        submission.jobId = started.job_id
        submission.job = started
        submission.notice = runningNotice
        onUpdate()
        poll(submission, initialDelay)
      } catch (e) {
        if (contexts.get(key) !== submission) return
        submission.error = e.message
        submission.notice = ''
        onUpdate()
      }
    }

    function fail(key, {task, modelId, targetDay, liveMode, message, keepResult = false}) {
      const previous = contexts.get(key)
      if (previous?.timer) clearTimeout(previous.timer)
      contexts.set(key, {
        ...(previous || {}), key, task, modelId, targetDay, liveMode: Boolean(liveMode),
        jobId: null, job: null, timer: null,
        result: keepResult ? (previous?.result || null) : null,
        notice: '', error: message,
      })
      onUpdate()
    }

    return {submit, poll, fail}
  }

  window.WindDeskShared = {
    esc, fmt, sum, mean, pad2, hour,
    DEFAULT_TASKS, ROLE_LABELS, DEFAULT_CURVE_NAMES, DEFAULT_CURVE_COLORS,
    taskMeta, formatLeadLabel, leadUnitTitle, curveLabel, curveColor,
    stepHoursFromSeries, energyFromSeries, referenceDiffText, confidenceText,
    atlasApi, createDemoMasker,
    contextKeyFor, isLiveResult, resolveResultView, evaluateModelDecision,
    normalizeCompletedResult, createJobManager,
  }
})()
