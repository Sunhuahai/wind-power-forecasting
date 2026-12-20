/* WindDesk 1.5 original 风迹航电三栏预测主视图 (restored from the pre-console
 * atlas implementation). Uses screen.css + atlas-instruments.js and the local
 * WindDesk /api/atlas service; links to the full 12-module black console. */
(() => {
  const $ = id => document.getElementById(id)
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
  const fmt = (v, d = 2) => v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v)) ? Number(v).toFixed(d) : '—'
  const sum = values => values.reduce((a, b) => a + Number(b || 0), 0)
  const mean = values => values.length ? sum(values) / values.length : 0
  const pad = n => String(n).padStart(2, '0')
  const hour = h => pad(((Number(h) % 24) + 24) % 24) + ':00'
  window.hour = hour
  window.pad = pad
  window.mean = mean
  window.$ = $
  const pad2 = n => String(n).padStart(2, '0')
  const padDate = d => String(d)

  const tasks = {
    day_ahead: {label:'日前', replayTask:'day', threshold:60, defaultLead:1},
    ultra_short: {label:'超短期', replayTask:'ultra', threshold:60, defaultLead:60},
    medium_term: {label:'中期七日', replayTask:'medium', threshold:40, defaultLead:4},
  }
  const curveNames = {V7:'空间风场网络', V38:'多源时序融合', V33:'分时效加权融合', V6:'集合风场融合', V2:'历史功率对照', V40:'时序注意力对照'}
  const curveColors = {actual:'#FFFFFF', V38:'#38BDF8', V7:'#38BDF8', V33:'#38BDF8', V6:'#94A3B8', V40:'#F59E0B', V2:'#598DC4'}
  const roleLabel = {champion:'主力', baseline:'基线', comparison:'对照', fallback:'后备'}
  const modelCurve = id => {
    if (!id) return null
    if (id.startsWith('v7_')) return 'V7'
    if (id.startsWith('v38_')) return 'V38'
    if (id.startsWith('v33_')) return 'V33'
    if (id.startsWith('v6_')) return 'V6'
    if (id.startsWith('v40_')) return 'V40'
    if (id.startsWith('v2_')) return 'V2'
    return null
  }

  const state = {
    task: 'day_ahead', mode: 'replay', algo: 'all', model: '',
    date: '', dates: [], replay: null, loadingReplay: false,
    leads: {ultra_short:60, medium_term:4},
    workspace: null, catalog: null, catalogError: '',
    output: null, outputs: {}, contexts: new Map(), leadChoices: new Map(), history: [], job: null, jobTimer: 0,
    error: '', notice: '', series: [], chart: null, mask: {active:false, station:'', map:{}, scheduled:false},
    replaySeq: 0, cursor: null, hoverIdx: -1, heatByHour: new Map(), litHeat: [], tipWidths: new Map(),
  }
  let width = 0, height = 0
  let clockTimer = null
  let maskObserver = null

  const taskInfo = id => tasks[id] || tasks.day_ahead
  const modelList = (task = state.task) => state.catalog?.models?.[task]?.models || []
  const selectedModel = () => modelList().find(m => m.id === state.model) || modelList().find(m => m.role === 'champion') || modelList()[0] || null
  const portableFor = (task = state.task) => state.catalog?.portable?.[task] || {}
  const liveIssueFor = (task = state.task) => task === 'ultra_short'
    ? (state.catalog?.portable?.[task]?.live_issue || null) : null
  const inputStatusFor = (task = state.task) => state.catalog?.inputs?.[task] || {}
  const recallFor = (task = state.task) => state.catalog?.recommendations?.[task] || null

  function liveModeFor(task = state.task) {
    const live = liveIssueFor(task)
    return Boolean(task === 'ultra_short' && live && live.target_day === state.date)
  }
  function contextKey() {
    const model = selectedModel()
    return [state.task, model?.id || '', state.date || '', liveModeFor() ? 'live' : 'fixed'].join('|')
  }
  function currentSubmission() {
    return state.contexts.get(contextKey()) || null
  }
  function currentResultView() {
    const submission = currentSubmission()
    const result = submission?.result || null
    if (!result) return null
    const liveResult = result.mode === 'portable_db_free_simulated_live_issue' || Boolean(result.issue_at)
    const map = result.series_by_lead && typeof result.series_by_lead === 'object' ? result.series_by_lead : {}
    const keys = Object.keys(map).sort((a, b) => Number(a) - Number(b))
    if (liveResult) {
      return {
        result, series: result.series || null, live: true, leadKeys: [], chosenLead: '',
        liveSteps: result.live_steps ?? (result.series?.labels?.length ?? null),
      }
    }
    if (keys.length) {
      const key = contextKey()
      let chosen = state.leadChoices.get(key)
      const fallback = result.default_lead ?? result.series?.lead_days ?? result.series?.lead_minutes ?? result.series?.lead ?? keys[0]
      if (chosen === undefined || !keys.includes(String(chosen))) chosen = String(fallback)
      if (!keys.includes(chosen)) chosen = keys[0]
      return {
        result, series: map[chosen] || result.series || null, live: false,
        leadKeys: keys, chosenLead: chosen, liveSteps: null,
      }
    }
    return {result, series: result.series || null, live: false, leadKeys: [], chosenLead: '', liveSteps: null}
  }
  function formatLeadLabel(task, value) {
    const number = Number(value)
    if (task === 'ultra_short') return number + ' 分钟'
    if (task === 'medium_term' || task === 'day_ahead') return 'D+' + number
    return String(number)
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
    const finite = (values || []).filter(value => value !== null && value !== undefined && Number.isFinite(Number(value))).map(Number)
    if (!finite.length) return null
    return finite.reduce((sum, value) => sum + value, 0) * stepHours
  }
  function referenceDiffText(result) {
    const value = result?.comparison?.max_abs_diff_kw
    return value === null || value === undefined || value === '' || !Number.isFinite(Number(value))
      ? '导出时验证最大差 —' : '导出时验证最大差 ' + Number(value).toFixed(4) + ' kW'
  }

  function currentLead() {
    if (state.task === 'ultra_short') return Number(state.leads.ultra_short || 60)
    if (state.task === 'medium_term') return Number(state.leads.medium_term || 4)
    return 1
  }

  async function api(params, timeout = 30000) {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeout)
    try {
      const response = await fetch('/api/atlas', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify(params), signal: controller.signal,
      })
      if (!response.ok) throw Error('本地 WindDesk 服务不可用')
      const result = await response.json()
      if (result?.error) throw Error(result.error)
      return result
    } catch (e) {
      throw Error(e.name === 'AbortError' ? '本地推理任务等待超时，可稍后查看本机批次' : e.message)
    } finally { clearTimeout(timer) }
  }

  function todayCST() {
    return new Date(Date.now() + 28800000).toISOString().slice(0, 10)
  }
  let clockEl = null, clockDate = null, clockTime = null
  function tickClock() {
    if (document.hidden) return
    const d = new Date(Date.now() + 28800000)
    const el = $('clock')
    if (!el) return
    if (clockEl !== el || !el.contains(clockDate) || !el.contains(clockTime)) {
      clockEl = el
      clockDate = document.createTextNode('')
      clockTime = document.createTextNode('')
      const span = document.createElement('span')
      span.appendChild(clockDate)
      const small = document.createElement('small')
      small.textContent = 'CST'
      el.replaceChildren(span, clockTime, small)
    }
    const iso = d.toISOString()
    const dateText = iso.slice(0, 10)
    const timeText = ' ' + iso.slice(11, 19) + ' '
    if (clockDate.nodeValue !== dateText) clockDate.nodeValue = dateText
    if (clockTime.nodeValue !== timeText) clockTime.nodeValue = timeText
  }

  function dateRange(task) {
    const info = inputStatusFor(task).data_time
    if (!info?.validation_start || !info?.validation_end_exclusive) return []
    const out = []
    const end = new Date(info.validation_end_exclusive + 'T00:00:00Z')
    for (let d = new Date(info.validation_start + 'T00:00:00Z'); d < end; d.setUTCDate(d.getUTCDate() + 1)) {
      out.push(d.toISOString().slice(0, 10))
    }
    return out.reverse()
  }

  function replayDates() {
    return state.replay ? Object.keys(state.replay).sort() : []
  }

  function syncDate(preferPortable = false) {
    let dates
    if (state.mode === 'replay') dates = replayDates()
    else {
      const portable = portableFor()
      const live = liveIssueFor()
      const fixed = portable?.available && portable.target_day ? [portable.target_day] : []
      const liveDays = live?.target_day && !fixed.includes(live.target_day) ? [live.target_day] : []
      const prefix = [...fixed, ...liveDays]
      dates = prefix.length
        ? [...prefix, ...dateRange(state.task).filter(d => !prefix.includes(d))]
        : dateRange(state.task)
    }
    state.dates = dates
    if (!dates.length) { state.date = ''; return }
    if (preferPortable && state.mode === 'run' && portableFor().available && portableFor().target_day) {
      state.date = portableFor().target_day
    } else if (!dates.includes(state.date)) {
      state.date = dates[dates.length - 1]
    }
  }

  // ---- demo masking (display only; internal data/ledger is untouched) ----
  const MASK_ATTRS = ['title', 'aria-label', 'placeholder']
  const MASK_SELECTOR = '[title],[aria-label],[placeholder]'
  function maskText(text) {
    if (!state.mask.active || !text) return text
    let out = state.mask.station ? String(text).split(state.mask.station).join('示范风电场') : String(text)
    for (const [pattern, alias] of state.mask.patterns || []) out = out.replace(pattern, alias)
    return out.replace(/\b24\.75\b/g, '已隐藏').replace(/\b109\.75\b/g, '已隐藏')
  }
  function maskTextNode(node) {
    if (!state.mask.active || !node || node.nodeType !== 3) return
    const parent = node.parentElement
    if (!parent || ['SCRIPT','STYLE','NOSCRIPT'].includes(parent.tagName)) return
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
  function maskSubtree(node) {
    if (!state.mask.active || !node) return
    if (node.nodeType === 3) { maskTextNode(node); return }
    if (node.nodeType !== 1) return
    if (node.matches?.(MASK_SELECTOR)) maskAttributes(node)
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT)
    while (walker.nextNode()) maskTextNode(walker.currentNode)
    for (const el of node.querySelectorAll(MASK_SELECTOR)) maskAttributes(el)
  }
  function applyDemoMask() {
    if (!state.mask.active) return
    document.title = maskText(document.title)
    maskSubtree(document.body)
  }
  function setupDemoMask(workspace) {
    if (!workspace?.demo) return
    state.mask.active = true
    state.mask.station = workspace.station || ''
    const map = {}
    Object.keys(workspace.turbines || {}).sort().forEach((id, i) => {
      map[id] = '机组' + pad2(i + 1)
    })
    state.mask.map = map
    state.mask.patterns = Object.entries(map).map(([id, alias]) => [
      new RegExp('\\b' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g'), alias,
    ])
    applyDemoMask()
    if (!maskObserver) {
      maskObserver = new MutationObserver(records => {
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
      maskObserver.observe(document.body, {
        childList: true, subtree: true, characterData: true,
        attributes: true, attributeFilter: MASK_ATTRS,
      })
    }
  }

  // ---- controls ----
  function switches(id, options, active) {
    const group = $(id)
    if (!group) return
    const signature = JSON.stringify(options)
    if (group.dataset.options !== signature) {
      group.replaceChildren(...options.map(([key, label]) => {
        const button = document.createElement('button')
        button.type = 'button'
        button.value = key
        button.textContent = label
        return button
      }))
      group.dataset.options = signature
    }
    for (const button of group.children) {
      const on = button.value === active
      button.setAttribute('aria-pressed', on ? 'true' : 'false')
      button.className = on ? 'on' : ''
    }
  }

  function algorithmOptions() {
    if (state.mode === 'replay') {
      const keys = state.algo === 'all' ? [] : [state.algo]
      const row = state.replay?.[state.date]
      const curveKeys = row ? Object.keys(row.curves || {}) : []
      return [['all', '全部对比'], ...curveKeys.map(k => [k, curveNames[k] || k])]
    }
    return modelList().map(m => [m.id, m.name + ' · ' + (roleLabel[m.role] || m.role)])
  }

  function renderControls() {
    switches('task', Object.entries(tasks).map(([k, v]) => [k, v.label]), state.task)
    const leadBox = $('leadBox')
    leadBox.hidden = state.mode !== 'replay' || state.task === 'day_ahead'
    if (!leadBox.hidden) {
      if (state.task === 'medium_term') {
        $('days').hidden = false
        $('minutes').hidden = true
        switches('days', Array.from({length:7}, (_, i) => [String(i + 1), 'D+' + (i + 1)]), String(currentLead()))
      } else {
        $('days').hidden = true
        $('minutes').hidden = false
        const slider = $('lead')
        slider.value = state.leads.ultra_short
        slider.style.setProperty('--position', (state.leads.ultra_short - 10) / 230 * 100 + '%')
        $('duration').textContent = state.leads.ultra_short + ' 分钟'
        $('prev').disabled = state.leads.ultra_short <= 10
        $('next').disabled = state.leads.ultra_short >= 240
      }
    }
    const options = algorithmOptions()
    if (!options.length) options.push(['all', '全部对比'])
    let active = state.algo
    if (!options.some(([key]) => key === active)) {
      active = state.mode === 'replay' ? 'all' : (selectedModel()?.id || options[0][0])
      state.algo = active
    }
    switches('algorithm', options, active)
    const dateSel = $('choice')
    const liveRun = state.mode === 'run' ? liveIssueFor() : null
    dateSel.innerHTML = state.dates.map(d => {
      const suffix = liveRun && d === liveRun.target_day ? `（模拟实时起报 ${String(liveRun.issue_at || '').slice(11)}）` : ''
      return `<option value="${esc(d)}" ${d === state.date ? 'selected' : ''}>${esc(d + suffix)}</option>`
    }).join('')
    dateSel.disabled = !state.dates.length
    $('modeSwitch').querySelectorAll('button').forEach(b => b.className = b.dataset.mode === state.mode ? 'on' : '')
  }

  async function loadReplay() {
    if (!taskInfo(state.task)) return
    const seq = ++state.replaySeq
    state.loadingReplay = true
    // Lightweight loading state; full render runs once when the replay arrives.
    renderHeader()
    renderControls()
    $('title').textContent = taskInfo(state.task).label + '验证回放'
    try {
      const lead = currentLead()
      const data = await api({action:'replay', task:taskInfo(state.task).replayTask, lead:Number(lead)})
      if (seq !== state.replaySeq) return
      state.replay = data
      syncDate()
      state.error = ''
    } catch (e) {
      if (seq !== state.replaySeq) return
      state.replay = null
      state.error = e.message
    } finally {
      if (seq === state.replaySeq) {
        state.loadingReplay = false
        if (state.mode === 'replay') render()
      }
    }
  }

  async function loadCatalog() {
    try {
      state.catalog = await api({action:'champions'})
      state.catalogError = ''
      const models = modelList()
      if (!models.some(m => m.id === state.model)) state.model = models.find(m => m.role === 'champion')?.id || models[0]?.id || ''
    } catch (e) {
      state.catalogError = e.message
    }
  }

  async function loadHistory() {
    try { state.history = await api({action:'list'}) } catch { state.history = [] }
  }

  async function selectTask(task) {
    if (!tasks[task]) return
    state.task = task
    state.error = ''
    state.notice = ''
    state.output = null
    state.replay = null
    state.date = ''
    if (state.mode === 'replay') {
      state.algo = 'all'
      await loadReplay()
    } else {
      const models = modelList(task)
      state.model = models.find(m => m.role === 'champion')?.id || models[0]?.id || ''
      state.algo = state.model || 'all'
      syncDate(true)
      render()
    }
  }

  async function setMode(mode) {
    if (mode !== 'replay' && mode !== 'run') return
    state.mode = mode
    state.error = ''
    state.notice = ''
    if (mode === 'replay') {
      state.algo = 'all'
      state.replay = null
      state.date = ''
      await loadReplay()
    } else {
      const models = modelList()
      state.model = models.find(m => m.role === 'champion')?.id || models[0]?.id || ''
      state.algo = state.model || 'all'
      syncDate(true)
      render()
    }
  }

  async function setLead(lead) {
    if (state.mode !== 'replay') return
    if (state.task === 'ultra_short') {
      lead = Math.max(10, Math.min(240, Math.round(lead / 10) * 10))
      if (lead === state.leads.ultra_short) return
      state.leads.ultra_short = lead
    } else if (state.task === 'medium_term') {
      lead = Math.max(1, Math.min(7, Math.round(lead)))
      if (lead === state.leads.medium_term) return
      state.leads.medium_term = lead
    } else return
    state.replay = null
    await loadReplay()
  }

  function decisionFor(model) {
    if (!model) return {name:'未配置', degraded:true, reason:'模型目录不可用'}
    const portable = portableFor()
    const input = inputStatusFor()
    if (model.role === 'fallback') {
      return {name:model.name, degraded:true, reason:'轻量后备：缺少可携带主力权重或输入切片时可用，不用于正式精度判断'}
    }
    if (model.role === 'baseline' || model.role === 'comparison') {
      return {name:model.name, degraded:true, reason:'对照/基线算法仅用于验证回放，不作为在线主力推理'}
    }
    const live = liveIssueFor()
    if (model.available && portable.available && portable.target_day === state.date) {
      return {name:model.name, degraded:false, reason:'可携带权重、变换与该目标日输入切片校验通过，无需训练库或数据库', portable_ready:true}
    }
    if (model.available && portable.available && live && live.target_day === state.date) {
      return {name:model.name, degraded:false,
        reason:'模拟实时起报输入切片校验通过（历史逐机 SCADA+NWP，无未来实测，未来 24 步），无需训练库或数据库', portable_ready:true, simulated_live:true}
    }
    const why = []
    if (!portable.available) why.push(portable.reason || '尚未导出可携带权重/变换制品')
    else if (portable.target_day !== state.date) why.push(`可携带制品覆盖 ${portable.target_day || '未知日期'}，当前目标日未导出输入切片`)
    const missing = input.missing || []
    if (missing.length) why.push(...missing.slice(0, 2))
    return {name:model.name, degraded:true, reason:why.join('；') || '可携带制品未就绪'}
  }

  function confidenceText(cal) {
    if (!cal) return '—'
    if (cal.probability == null) return cal.note || '样本不足，不输出概率'
    return `${(cal.probability * 100).toFixed(1)}%（${cal.hits}/${cal.days} 个完整日）`
  }

  // ---- side / details ----
  function renderStation() {
    const info = taskInfo(state.task)
    const row = state.mode === 'replay' ? state.replay?.[state.date] : null
    const portableSeries = currentResultView()?.series
    let values = null
    if (row?.actual) values = row.actual
    else if (portableSeries?.values_mw) values = portableSeries.values_mw
    else if (state.output?.output?.forecasts) {
      const first = Object.values(state.output.output.forecasts)[0]
      values = first?.power || null
    }
    if (!values || values.length < 24) values = Array.from({length:24}, (_, i) => values?.[i % values.length] ?? null)
    const hourly = Array.from({length:24}, (_, i) => {
      if (values.length === 24) return Number(values[i])
      const a = Math.floor(i * values.length / 24), b = Math.floor((i + 1) * values.length / 24)
      const part = values.slice(a, Math.max(a + 1, b)).map(Number).filter(Number.isFinite)
      return part.length ? mean(part) : null
    })
    const peak = Math.max(...hourly.filter(Number.isFinite))
    const peakHour = hourly.indexOf(peak)
    $('scope').innerHTML = (state.mode === 'replay' ? '验证回放场站' : '预测试算场站') +
      '<span class="reading">' + (Number.isFinite(peak) ? peak.toFixed(2) + ' <small>MW</small><em>' + hour(peakHour) + ' 峰值</em>' : '—') + '</span>'
    $('windDial').innerHTML = windClock(values.length === 24 ? hourly : hourly)
    $('siteInfo').innerHTML = pair('展示时长', '24 h') + pair('曲线间隔', '1 h') +
      pair('评分间隔', '10 min') + pair('数据来源', state.mode === 'replay' ? '历史验证回放' : '本机试算') +
      pair('实时 SCADA', '未接入')
    $('desc').textContent = state.mode === 'replay'
      ? `${info.label}授权验证窗 · 冻结共同完整日与逐小时功率 · 非实时预测`
      : `${info.label}本机试算 · 固定历史验证切片或轻量 GFS 后备 · 不读取未来实测`
  }

  function renderLeftBottom() {
    const info = taskInfo(state.task)
    if (state.mode === 'replay' && state.replay) {
      const dates = Object.keys(state.replay).sort()
      const row = state.replay[state.date]
      const keys = row ? Object.keys(row.curves || {}) : []
      let html = `<div class="row"><h2>验证期日均准确率${micro('VALIDATION MEAN')}</h2><span class="status">${dates.length} 日</span></div><p>${esc(info.label)} · 提前${state.task === 'medium_term' ? '日 ' + currentLead() : '量 ' + currentLead() + (state.task === 'ultra_short' ? ' 分钟' : '')}</p>`
      for (const key of keys) {
        const avg = mean(dates.map(d => state.replay[d]?.scores?.[key]).filter(Number.isFinite))
        html += bar(curveNames[key] || key, avg.toFixed(2) + '%', avg / 100)
      }
      if (row) {
        for (const key of keys) {
          const mae = mean(row.curves[key].map((v, i) => Math.abs(v - row.actual[i])))
          html += `<div class="source"><strong>${esc(curveNames[key] || key)} · 当日 MAE</strong><b>${mae.toFixed(2)} MW</b></div>`
        }
      }
      html += '<p class="detail">原生 10 分钟研究代理口径，非正式 15 分钟场站考核；共同完整日对齐。</p>'
      $('leftBottom').innerHTML = html
      return
    }
    const model = selectedModel()
    const decision = decisionFor(model)
    const cal = model?.calibration
    let html = `<div class="row"><h2>当前试算摘要${micro('RUN STATUS')}</h2><span class="${decision.degraded ? 'warn' : 'status'}">${decision.degraded ? '降级/后备' : '主力就绪'}</span></div>`
    html += `<p>${esc(decision.name)} · ${esc(decision.reason)}</p>`
    if (cal && cal.probability != null) {
      html += bar('历史达标频率', (cal.probability * 100).toFixed(1) + '%', cal.probability)
    } else {
      html += '<p class="warn">历史校准样本不足或不适用，不输出概率。</p>'
    }
    html += `<p class="detail">实时采集账本：${esc(inputStatusFor().nwp_sync?.target_day || '未发现')} · ${inputStatusFor().nwp_sync?.ok ? '七源齐备' : '未齐备'} · 未接入实时特征切片</p>`
    $('leftBottom').innerHTML = html
  }

  function renderRight() {
    const model = selectedModel()
    const decision = decisionFor(model)
    const portable = portableFor()
    const input = inputStatusFor()
    const rec = recallFor()
    const cal = model?.calibration
    const live = liveIssueFor()
    const liveDay = Boolean(state.task === 'ultra_short' && live && live.target_day === state.date)
    const submission = currentSubmission()
    const resultView = currentResultView()
    const currentResult = resultView?.result || null
    const resultIsLive = Boolean(currentResult && (currentResult.mode === 'portable_db_free_simulated_live_issue' || currentResult.issue_at))
    const panelLabel = state.mode === 'replay'
      ? '验证集回放（冻结历史）'
      : currentResult ? (resultIsLive ? '模拟实时起报推理（历史SCADA+NWP，无未来实测）' : '可携带主力推理（无训练库/无数据库）')
      : state.output ? '轻量 GFS 后备试算（未调用主力）' : '尚未运行面板推理'
    const statusLabel = state.mode === 'replay'
      ? '回放口径（非在线预测）'
      : currentResult ? (resultIsLive ? '模拟实时起报完成 · 未来 24 步' : '可携带主力推理完成')
      : state.output ? '降级：当前展示轻量后备'
      : liveDay ? '模拟实时起报就绪（历史SCADA+NWP，无未来实测）'
      : decision.degraded ? '降级：主力可携带制品未就绪' : '可携带主力就绪（尚未运行）'

    $('side').innerHTML = '模型可信度' + micro('TRUST')
    $('sideNote').textContent = (model?.name || '—') + ' · ' + (cal?.basis || '独立校准')
    let list = ''
    if (cal) list += confidencePanel(cal)
    list += `<div class="source"><strong>当前选择</strong><span>${esc(model?.name || '—')}</span></div>`
    list += `<div class="source"><strong>历史达标频率</strong><span>${esc(confidenceText(cal))}</span></div>`
    list += `<div class="source"><strong>阈值口径</strong><span>${model ? Math.round((model.threshold || 0) * 100) + '% 研究代理' : '—'}</span></div>`
    if (rec) {
      list += `<div class="source"><strong>前向推荐</strong><span>${rec.delta_vs_champion == null ? '样本不足' : fmt(rec.delta_vs_champion * 100, 2) + ' pp · ' + rec.same_sample_days + ' 日'}</span></div>`
    }
    list += `<p class="note">${esc(rec?.warning || (rec && rec.delta_vs_champion != null && rec.delta_vs_champion <= 0
      ? '历史前向未超过固定主力，不自动切换；历史验证代理不代表本次正确概率。'
      : '历史验证代理口径，不代表本次正确概率；前向未超过固定主力时不自动切换。'))}</p>`
    $('list').innerHTML = list

    const portableText = portable.available
      ? `已校验 · 覆盖 ${portable.target_day || '未知日期'}${live ? ' · 模拟起报 ' + live.target_day : ''}`
      : (portable.reason || '尚未导出可携带权重/变换制品')
    const canInfer = model?.role === 'champion' && portable.available && (portable.target_day === state.date || liveDay)
    const notice = submission?.notice || state.notice
    const job = submission?.job || state.job || null
    const error = submission?.error || state.error
    let html = `<div class="row"><h2>模型与降级${micro('MODEL / DEGRADE')}</h2><span class="${decision.degraded && state.mode !== 'replay' && !currentResult ? 'warn' : 'status'}">${esc(state.mode === 'replay' ? '回放' : decision.degraded && !currentResult ? '降级' : '本地')}</span></div>`
    html += `<div class="at-kv"><span>当前选择</span><b>${esc(model?.name || '—')}</b></div>`
    html += `<div class="at-kv"><span>面板实际采用</span><b>${esc(panelLabel)}</b></div>`
    html += `<div class="at-kv"><span>可携带权重</span><b class="${portable.available ? 'at-ok' : 'at-warn'}">${esc(portableText)}</b></div>`
    html += `<div class="at-kv"><span>状态</span><b class="${state.mode === 'replay' || currentResult ? 'at-ok' : 'at-warn'}">${esc(statusLabel)}</b></div>`
    html += `<div class="at-kv"><span>原因</span><b>${esc(decision.reason)}</b></div>`
    html += `<div class="at-kv"><span>验证目标日</span><b>${esc(state.date || '—')}</b></div>`
    const fixedReady = portable.available && portable.target_day === state.date
    const liveReady = portable.available && liveDay
    html += `<div class="at-kv"><span>${liveDay ? '模拟实时起报切片' : '固定验证切片'}</span><b class="${fixedReady || liveReady ? 'at-ok' : 'at-warn'}">${liveReady ? '就绪（历史SCADA+NWP，无未来实测 · 未来 24 步）' : fixedReady ? '就绪（固定历史验证）' : '未导出 / 不可用'}</b></div>`
    html += `<div class="at-kv"><span>当前实时采集 D+1</span><b>${esc(input.nwp_sync?.target_day ? (input.nwp_sync.target_day + ' · ' + (input.nwp_sync.ok ? '七源齐备' : '未齐备') + ' · 未接入实时特征切片') : '未发现七源账本')}</b></div>`
    if (resultView?.leadKeys?.length > 1) {
      html += `<div class="at-kv"><span>${state.task === 'ultra_short' ? '提前量' : '提前日'}</span><b><select id="inferLead" aria-label="可携带推理提前量">` +
        resultView.leadKeys.map(key => `<option value="${esc(key)}" ${key === resultView.chosenLead ? 'selected' : ''}>${esc(formatLeadLabel(state.task, key))}</option>`).join('') +
        `</select></b></div>`
    } else if (resultIsLive && resultView?.liveSteps) {
      html += `<div class="at-kv"><span>推理步数</span><b>模拟单次起报 · 保留 ${esc(resultView.liveSteps)} 步（不按提前量拆分）</b></div>`
    }
    html += `<div class="at-kv"><span>导出时验证最大差</span><b class="${currentResult ? 'at-ok' : ''}">${currentResult ? esc(referenceDiffText(currentResult)) : '—'}</b></div>`
    html += `<div class="at-note">${esc(state.mode === 'replay'
      ? '当前展示固定验证目标的冻结回放，与实时预测分离；它不读取未来实测标签。'
      : liveDay
        ? `当前为模拟实时起报：历史逐机 SCADA+NWP 因果输入构建到未来 24 步，起报后实测/参考均置空；未接入现场实时 SCADA，不等同于生产实时预测。`
        : (portable.available && portable.target_day === state.date
          ? '当前为固定历史验证目标日与验证输入切片；它不等同于实时预测，也不读取未来实测标签。'
          : '当前没有该目标日的可携带主力输入切片；只展示后备试算或等待导出，不宣称完成实时主力预测。'))}</div>`
    html += `<div class="at-actions">`
    if (state.mode === 'run') {
      html += `<button type="button" class="at-btn primary" id="runInfer" ${canInfer ? '' : 'disabled'}>${model?.role === 'champion' ? '运行可携带主力推理' : '选择主力模型后可运行'}</button>`
      if (state.task === 'day_ahead') {
        html += `<button type="button" class="at-btn" id="runDemo">内置示例</button><button type="button" class="at-btn" id="runImport">导入 GFS request.json</button><input type="file" id="runFile" accept=".json">`
      }
    }
    html += `</div>`
    if (notice) html += `<div class="at-job">${esc(notice)}</div>`
    if (job) {
      html += `<div class="at-job">任务 ${esc(job.state)}`
      if (job.comparison) html += ` · ${job.comparison.samples} 点${job.comparison.max_abs_diff_kw != null ? ' · 逐点最大差 ' + fmt(job.comparison.max_abs_diff_kw, 4) + ' kW' : ''}`
      if (job.error) html += ` · ${esc(job.error)}`
      html += `</div>`
    }
    if (currentResult) html += `<div class="at-job">${esc(referenceDiffText(currentResult))}（导出时参考值，非本次独立实测）</div>`
    if (error) html += `<div class="at-error" role="alert">${esc(error)}</div>`
    if (state.catalog?.degraded_runtime) html += `<div class="at-note at-warn">${esc(state.catalog.degraded_runtime)}</div>`
    const historyOptions = state.history.map(r => `<option value="${r.id}">#${r.id} · ${esc(r.target || '示例')} · ${esc(String(r.created || '').slice(5, 16).replace('T', ' '))}</option>`).join('')
    html += `<div class="at-kv" style="margin-top:8px"><span>本机批次</span><b><select id="batchSelect" aria-label="本机预测批次"><option value="">选择已保存批次…</option>${historyOptions}</select></b></div>`
    html += `<div class="at-note">回放与试算分离；同一后端供原版与风迹两种外壳共用，演示脱敏只影响显示。“导出时验证最大差”来自导出制品参考值，不是本次独立实测。</div>`
    $('rightBottom').innerHTML = html
    const infer = $('runInfer')
    if (infer) infer.onclick = startPortable
    const leadSelect = $('inferLead')
    if (leadSelect) leadSelect.onchange = () => {
      state.leadChoices.set(contextKey(), leadSelect.value)
      render()
    }
    const demo = $('runDemo')
    if (demo) demo.onclick = runDemo
    const imp = $('runImport'), file = $('runFile')
    if (imp && file) {
      imp.onclick = () => file.click()
      file.onchange = async () => {
        const picked = file.files[0]
        if (!picked) return
        file.value = ''
        if (picked.size > 30000) { state.error = '请选择采集程序生成的 request.json（小于 30 KB）'; render(); return }
        try {
          const request = JSON.parse(await picked.text())
          const result = await api({action:'run', request}, 90000)
          state.output = result
          state.error = ''
          state.notice = ''
        } catch (e) { state.error = '气象文件格式或试算无效：' + e.message }
        render()
      }
    }
    const select = $('batchSelect')
    if (select) {
      select.onchange = async () => {
        if (!select.value) return
        try {
          const out = await api({action:'read', id:Number(select.value)})
          state.task = 'day_ahead'
          state.mode = 'run'
          state.algo = selectedModel()?.id || 'all'
          state.output = {output: out}
          state.contexts.clear(); state.leadChoices.clear()
          state.error = ''
          state.notice = '已读取本机历史批次；不改变验证冻结数据。'
          syncDate()
        } catch (e) { state.error = e.message }
        render()
      }
    }
  }

  async function runDemo() {
    state.error = ''
    state.notice = '正在运行本机轻量 GFS 后备试算（非主力模型）…'
    render()
    try {
      const result = await api({action:'demo'}, 90000)
      state.output = result
      state.notice = '轻量后备试算完成；未调用主力模型。'
    } catch (e) { state.error = e.message; state.notice = '' }
    render()
  }

  async function startPortable() {
    const model = selectedModel()
    const portable = portableFor()
    const live = liveIssueFor()
    const liveMode = Boolean(model && model.role === 'champion' && model.available && portable.available && live && live.target_day === state.date)
    if (!model || model.role !== 'champion') {
      const key = contextKey()
      state.contexts.set(key, {key, error:'请选择主力模型后再运行可携带推理', notice:'', job:null, result:null})
      render(); return
    }
    if (!portable.available || (portable.target_day !== state.date && !liveMode)) {
      const key = contextKey()
      state.contexts.set(key, {key, error: portable.available
        ? `可携带制品覆盖 ${portable.target_day || '未知日期'}${live ? ' / 模拟起报 ' + live.target_day : ''}，当前目标日未导出输入切片`
        : (portable.reason || '尚未导出自有可信权重与变换制品'), notice:'', job:null, result:null})
      render(); return
    }
    const key = contextKey()
    const previous = state.contexts.get(key)
    if (previous?.timer) clearTimeout(previous.timer)
    const submission = {
      key, task: state.task, modelId: model.id, targetDay: state.date, liveMode,
      jobId: null, job: null, timer: null, result: null, notice: '正在提交可携带主力推理任务（无需训练库/数据库）…', error: '',
    }
    state.contexts.set(key, submission)
    state.error = ''
    state.notice = ''
    render()
    try {
      const started = await api({action:'champion_infer', task:state.task, target_day:state.date})
      if (state.contexts.get(key) !== submission) return
      if (!started?.job_id) throw Error('本地服务未返回推理任务编号')
      submission.jobId = started.job_id
      submission.job = started
      submission.notice = '推理任务已启动，正在后台加载固定验证输入切片与权重…'
      render()
      pollJob(submission, 60)
    } catch (e) {
      if (state.contexts.get(key) !== submission) return
      submission.error = e.message
      submission.notice = ''
      render()
    }
  }

  function pollJob(submission, delay = 60) {
    if (!submission || state.contexts.get(submission.key) !== submission || !submission.jobId) return
    submission.timer = setTimeout(async () => {
      submission.timer = null
      if (state.contexts.get(submission.key) !== submission) return
      let retry = false
      try {
        const job = await api({action:'champion_job', job_id:submission.jobId})
        if (state.contexts.get(submission.key) !== submission) return
        if (!job || job.job_id !== submission.jobId) throw Error('推理任务编号不匹配')
        submission.job = job
        if (job.state === 'done') {
          submission.notice = '可携带模型推理完成。'
          submission.error = ''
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
            future_steps: result.future_steps || (job.comparison || {}).future_steps || null,
          }
          if (!submission.result.series && Object.keys(submission.result.series_by_lead).length) {
            const keys = Object.keys(submission.result.series_by_lead).sort((a,b) => Number(a)-Number(b))
            const fallback = submission.result.default_lead ?? keys[0]
            submission.result.series = submission.result.series_by_lead[String(fallback)] || submission.result.series_by_lead[keys[0]]
          }
        } else if (job.state === 'error') {
          submission.error = job.error || '推理失败'
          submission.notice = ''
        } else retry = true
      } catch (e) {
        if (state.contexts.get(submission.key) !== submission) return
        submission.error = e.message
        submission.notice = ''
      }
      render()
      if (retry) pollJob(submission, Math.min(300, Math.max(100, Math.round(delay * 1.5))))
    }, delay)
  }

  // ---- chart / stats ----
  function valueAt(series, h, n) {
    const index = Math.max(0, Math.min(n - 1, Math.round(h)))
    const v = Number(series.values?.[index])
    return Number.isFinite(v) ? v : null
  }

  function prepareSeriesReplay() {
    const row = state.replay?.[state.date]
    if (!row) return {labels: [], series: []}
    const labels = Array.from({length: row.actual.length}, (_, i) => hour(i))
    const keys = Object.keys(row.curves || {}).filter(k => state.algo === 'all' || k === state.algo)
    const series = [{label:'实测', values:row.actual, color:'#FFFFFF', dash:false, fill:true, key:'actual'}]
    keys.forEach((key, idx) => {
      series.push({label:curveNames[key] || key, values:row.curves[key], color:curveColors[key] || (idx ? '#F59E0B' : '#38BDF8'), dash:idx > 0 && key !== Object.keys(row.curves)[0], key})
    })
    return {labels, series, row}
  }

  function prepareSeriesRun() {
    const view = currentResultView()
    const portable = view?.result || null
    if (view?.series) {
      const s = view.series
      const values = s.values_mw || []
      const liveResult = view.live
      const title = liveResult ? '模拟实时起报（未来 24 步）' : '可携带主力推理'
      const portableInfo = {...portable, series: s, leadKeys: view.leadKeys, chosenLead: view.chosenLead, liveSteps: view.liveSteps}
      return {
        labels: s.labels || values.map((_, i) => String(i)),
        series: [{label:title, values, color:'#38BDF8', dash:false, fill:true, key:'portable'}],
        portable: portableInfo,
      }
    }
    const out = state.output?.output
    if (out?.forecasts) {
      const labels = Array.from({length: out.forecasts[Object.keys(out.forecasts)[0]].power.length}, (_, i) => hour(i))
      const colors = ['#38BDF8', '#94A3B8', '#F59E0B']
      return {
        labels,
        series: Object.entries(out.forecasts).map(([key, value], i) => ({
          label: key === 'LightGBM' ? '风速梯度树' : key === 'Spline' ? '风速样条曲线' : key,
          values: value.power, color: colors[i % colors.length], dash: i > 0, fill: i === 0, key,
        })),
        output: out,
      }
    }
    return {labels: [], series: []}
  }

  function renderStats() {
    const allValues = state.series.flatMap(s => s.values).filter(Number.isFinite)
    if (!allValues.length) { $('stats').innerHTML = ''; return }
    const peak = Math.max(...allValues)
    const limit = Math.max(5, Math.ceil(peak / 5) * 5)
    const main = state.series[0]?.values || []
    const meanValue = mean(main)
    const stats = []
    if (state.mode === 'replay') {
      const row = state.replay?.[state.date]
      const keys = Object.keys(row?.curves || {})
      const targetKey = state.algo !== 'all' ? state.algo : keys[0]
      const score = row?.scores?.[targetKey]
      stats.push(['预计电量', (meanValue * 24).toFixed(1), 'MWh', 'ENERGY', limit * 24])
      stats.push(['平均功率', meanValue.toFixed(1), 'MW', 'AVG POWER', limit])
      stats.push([`${curveNames[targetKey] || targetKey || '模型'} · 日准确率`, score == null ? '—' : Number(score).toFixed(2), '%', 'GX PROXY', 100])
    } else if (currentResultView()?.result) {
      const view = currentResultView()
      const result = view.result
      const diff = result.comparison?.max_abs_diff_kw
      const energy = energyFromSeries(view.series, view.series?.values_mw || [])
      stats.push(['十机平均功率', meanValue.toFixed(2), 'MW', 'AVG POWER', limit])
      stats.push(['峰值功率', peak.toFixed(2), 'MW', 'PEAK POWER', limit])
      stats.push(['预计电量', energy === null ? '—' : energy.toFixed(1), 'MWh', 'ENERGY', energy === null ? 0 : Math.max(1, energy)])
      stats.push(['导出时验证最大差', diff != null ? fmt(diff, 4) : '—', 'kW', 'REFERENCE DIFF', Math.max(1e-6, Number(diff) || 0)])
    } else if (state.output?.output) {
      const out = state.output.output
      stats.push(['十机平均功率', meanValue.toFixed(2), 'MW', 'AVG POWER', limit])
      stats.push(['峰值功率', peak.toFixed(2), 'MW', 'PEAK POWER', limit])
      stats.push(['双模型分歧', fmt(out.disagreement_mw, 2), 'MW', 'DIVERGENCE', Math.max(1, Number(out.disagreement_mw) || 0)])
    }
    $('stats').innerHTML = stats.map(([label, value, suffix, caption, lim]) => {
      const gauge = lim > 0 && Number.isFinite(Number(value)) ? arcGauge(Math.max(0, Math.min(Number(lim), Number(String(value).replace('—','0')) || 0)), lim, suffix) : ''
      return `<div class="stat">${gauge}<div><span>${esc(label)}</span>${micro(caption)}<b>${esc(value)}</b><small>${esc(suffix)}</small></div></div>`
    }).join('')
  }

  function renderLegend() {
    $('legend').innerHTML = state.series.map(s =>
      `<button type="button" class="key ${s.dash ? 'dashed ' : ''}${s.hidden ? 'off' : ''}" aria-pressed="${s.hidden ? 'false' : 'true'}" data-key="${esc(s.key)}"><i style="--c:${s.color}"></i>${esc(s.label)}</button>`
    ).join('')
    $('legend').querySelectorAll('button').forEach(button => {
      button.onclick = () => {
        const target = state.series.find(s => s.key === button.dataset.key)
        if (!target) return
        if (state.series.filter(s => !s.hidden).length <= 1 && !target.hidden) return
        target.hidden = !target.hidden
        renderLegend(); drawChart()
      }
    })
  }

  function drawChart() {
    const svg = $('chart')
    const shown = state.series.filter(s => !s.hidden)
    state.hoverIdx = -1
    state.tipWidths.clear()
    if (!shown.length || !state.labels.length) {
      svg.innerHTML = '<text x="50%" y="50%" text-anchor="middle" fill="#64748B" font-size="12">暂无有效曲线</text>'
      $('tip').hidden = true
      state.cursor = null
      return
    }
    width = svg.clientWidth || svg.parentElement?.clientWidth || 640
    height = svg.clientHeight || 220
    const all = shown.flatMap(s => s.values).filter(Number.isFinite)
    const peak = Math.max(1, ...all)
    const floor = Math.min(0, ...all)
    const step = Math.max(1, Math.ceil((peak - floor) / 5))
    const low = Math.floor(floor / step) * step
    const high = Math.ceil(peak / step) * step || step
    const n = state.labels.length
    const x = i => 36 + (width - 56) * i / Math.max(1, n - 1)
    const y = v => 12 + (high - v) * (height - 44) / Math.max(1e-9, high - low)
    state.chart = {x, y, n, low, high, width, height}
    let html = '<defs><linearGradient id="under" x2="0" y2="1"><stop stop-color="#38BDF8" stop-opacity=".15"/><stop offset="1" stop-color="#38BDF8" stop-opacity="0"/></linearGradient></defs>'
    for (let v = low; v <= high + 1e-9; v += step) {
      const yy = y(v)
      html += `<path d="M36 ${yy}H${x(n - 1)}" stroke="white" stroke-opacity=".05"/><text x="27" y="${yy + 4}" text-anchor="end">${fmt(v, 0)}</text>`
    }
    const tickIndexes = n <= 24
      ? (width < 510 ? [0, 6, 12, 18, 23] : [0, 3, 6, 9, 12, 15, 18, 21, 23])
      : Array.from({length: 7}, (_, i) => Math.round(i * (n - 1) / 6))
    for (const idx of tickIndexes) {
      const label = n <= 24 ? hour(idx) : String(state.labels[idx] ?? idx).slice(0, 8)
      html += `<text x="${x(idx)}" y="${height - 7}" text-anchor="middle">${esc(label)}</text>`
    }
    for (const s of shown) {
      let path = ''
      let prevValid = false
      for (let i = 0; i < n; i++) {
        const v = s.values[i]
        if (!Number.isFinite(v)) { prevValid = false; continue }
        path += (prevValid ? 'L' : 'M') + x(i) + ' ' + y(v) + ' '
        prevValid = true
      }
      if (s.fill && path) {
        const first = s.values.findIndex(Number.isFinite)
        const last = s.values.length - 1 - [...s.values].reverse().findIndex(Number.isFinite)
        if (first >= 0 && last >= first) html += `<path d="${path}L${x(last)} ${y(low)}H${x(first)}Z" fill="url(#under)"/>`
      }
      html += `<path d="${path}" stroke="${s.color}" fill="none" stroke-linejoin="round" ${s.dash ? 'stroke-width="1.5" stroke-dasharray="6 5"' : 'stroke-width="2"'} />`
    }
    if (!shown.some(s => s.values.some(Number.isFinite))) html += '<text x="50%" y="50%" text-anchor="middle">暂无有效预报</text>'
    svg.innerHTML = `<g font-size="11" fill="#94A3B8">${html}</g><g id="cursor"></g>`
    state.cursor = svg.querySelector('#cursor')
  }

  $('plot') && ($('plot').onpointermove = handlePlotPointer)
  $('plot') && ($('plot').onpointerdown = handlePlotPointer)
  $('plot') && ($('plot').onpointerleave = () => {
    for (const cell of state.litHeat) cell.classList.remove('lit')
    state.litHeat = []
    state.hoverIdx = -1
    $('tip').hidden = true
    if (state.cursor) state.cursor.replaceChildren()
  })

  function handlePlotPointer(event) {
    if (!state.chart || !state.series.length) return
    const {x, y, n, width: w, height: h} = state.chart
    const box = $('chart').getBoundingClientRect()
    const idx = Math.max(0, Math.min(n - 1, Math.round((event.clientX - box.left - 36) * (n - 1) / Math.max(1, w - 56))))
    if (state.hoverIdx === idx) return
    state.hoverIdx = idx
    const shown = state.series.filter(s => !s.hidden)
    let tip = '<div>' + esc(state.labels[idx] ?? idx) + ' <small>CST</small></div>'
    let markers = ''
    for (const s of shown) {
      const v = s.values[idx]
      if (Number.isFinite(v)) {
        tip += `<div><i style="display:inline-block;width:7px;height:7px;margin-right:6px;background:${s.color}"></i>${esc(s.label)}<b>${fmt(v, 2)} MW</b></div>`
        markers += `<circle cx="${x(idx)}" cy="${y(v)}" r="2.5" fill="${s.color}"/>`
      }
    }
    if (state.cursor) state.cursor.innerHTML = `<path stroke="#8ca5b4" stroke-dasharray="4 3" d="M${x(idx)} 8V${h - 32}"/>${markers}`
    const tipEl = $('tip')
    tipEl.innerHTML = tip
    tipEl.hidden = false
    let tipWidth = state.tipWidths.get(idx)
    if (tipWidth === undefined) {
      tipWidth = tipEl.offsetWidth
      state.tipWidths.set(idx, tipWidth)
    }
    tipEl.style.left = Math.max(0, Math.min(w - tipWidth, x(idx) > w / 2 ? x(idx) - tipWidth - 11 : x(idx) + 11)) + 'px'
    tipEl.style.top = '4%'
    for (const cell of state.litHeat) cell.classList.remove('lit')
    const lit = state.heatByHour.get(idx) || []
    for (const cell of lit) cell.classList.add('lit')
    state.litHeat = lit
  }

  function renderCenter() {
    const info = taskInfo(state.task)
    let prepared
    if (state.mode === 'replay') prepared = prepareSeriesReplay()
    else prepared = prepareSeriesRun()
    state.labels = prepared.labels
    state.series = prepared.series
    const row = prepared.row
    const portable = prepared.portable
    const output = prepared.output
    $('models').hidden = state.series.length === 0 && state.mode === 'replay'
    if (state.mode === 'replay') {
      $('title').innerHTML = `${esc(state.date || '—')} ${esc(info.label)}功率回放`
      $('models').innerHTML = row ? Object.keys(row.curves || {}).map((key, i) =>
        `<button type="button" data-model="${esc(key)}" aria-pressed="${state.algo === key}" class="${state.algo === key ? 'on' : ''}"><span>${esc(curveNames[key] || key)}</span> ${esc(key)}</button>`
      ).join('') : ''
      $('heading').innerHTML = '预测与实测' + micro('HOURLY POWER (MW)')
      $('sub').textContent = row
        ? `目标日 ${state.date} · 十机总功率小时均值 · 实测 / 预测 / 对照 · 提前${state.task === 'medium_term' ? '日 D+' + currentLead() : state.task === 'ultra_short' ? ' ' + currentLead() + ' 分钟' : ' D+1'}`
        : (state.loadingReplay ? '正在读取验证回放…' : '暂无验证回放数据')
      if (!row && !state.loadingReplay) $('title').textContent = `${info.label}验证回放`
    } else if (portable) {
      const liveResult = portable.mode === 'portable_db_free_simulated_live_issue' || Boolean(portable.issue_at)
      $('title').innerHTML = `${esc(portable.target_day || state.date)} ${esc(info.label)}${liveResult ? '模拟实时起报' : '可携带推理'}`
      $('models').innerHTML = modelList().map(m =>
        `<button type="button" data-model="${esc(m.id)}" aria-pressed="${state.algo === m.id}" class="${state.algo === m.id ? 'on' : ''}"><span>${esc(m.name)}</span> ${roleLabel[m.role] || ''}</button>`
      ).join('')
      $('heading').innerHTML = (liveResult ? '模拟实时起报（未来 24 步）' : '可携带主力推理') + micro(liveResult ? 'SIMULATED LIVE ISSUE' : 'PORTABLE DB-FREE')
      const leadSuffix = portable.leadKeys?.length > 1
        ? ` · 当前${state.task === 'ultra_short' ? '提前量 ' : '提前日 '}${formatLeadLabel(state.task, portable.chosenLead)}`
        : portable.liveSteps ? ` · 保留 ${portable.liveSteps} 步` : ''
      $('sub').textContent = liveResult
        ? `起报 ${String(portable.issue_at || '').slice(0, 16)} · 历史逐机SCADA+NWP因果输入 · 无未来实测 · 未来 ${portable.future_steps || 24} 步 × 10 机 · ${referenceDiffText(portable)}${leadSuffix}`
        : `十机合计 · MW · 无训练库/无数据库 · 验证输入切片固定历史 · ${referenceDiffText(portable)}${leadSuffix}`
    } else if (output) {
      $('title').innerHTML = `${esc(output.target_day || state.date)} ${esc(info.label)}后备试算`
      $('models').innerHTML = modelList().map(m =>
        `<button type="button" data-model="${esc(m.id)}" aria-pressed="${state.algo === m.id}" class="${state.algo === m.id ? 'on' : ''}"><span>${esc(m.name)}</span> ${roleLabel[m.role] || ''}</button>`
      ).join('')
      $('heading').innerHTML = '轻量 GFS 后备试算' + micro('FALLBACK / DEGRADED')
      $('sub').textContent = `北京时间接收 ${String(output.received_at || '').slice(0, 16).replace('T', ' ')} · 十机合计小时均值 · 未调用主力模型`
    } else {
      $('title').innerHTML = `${esc(info.label)}${state.mode === 'replay' ? '验证回放' : '预测试算'}`
      $('models').innerHTML = modelList().map(m =>
        `<button type="button" data-model="${esc(m.id)}" aria-pressed="${state.algo === m.id}" class="${state.algo === m.id ? 'on' : ''}"><span>${esc(m.name)}</span> ${roleLabel[m.role] || ''}</button>`
      ).join('')
      $('heading').innerHTML = '等待本地数据' + micro('READY')
      $('sub').textContent = state.mode === 'replay'
        ? (state.loadingReplay ? '正在读取验证回放…' : '选择任务与提前量加载冻结验证曲线')
        : '验证目标日切片或轻量 GFS 示例就绪后可运行；不会伪造实时或主力预测。'
    }
    $('models').querySelectorAll('button').forEach(button => {
      button.onclick = () => {
        if (state.mode === 'replay') { state.algo = button.dataset.model; render() }
        else {
          state.algo = button.dataset.model
          state.model = button.dataset.model
          state.error = ''
          render()
        }
      }
    })
    renderStats()
    renderLegend()
    drawChart()
    const resultLive = Boolean(state.mode === 'run' && portable && (portable.mode === 'portable_db_free_simulated_live_issue' || portable.issue_at))
    $('note').textContent = state.mode === 'replay'
      ? '历史验证回放：共同完整日对齐，原生 10 分钟研究代理口径；非正式场站考核，不代表实时预测。'
      : resultLive
        ? '模拟实时起报：用历史逐机 SCADA + NWP 在验证窗内按真实起报时刻构建因果输入，未来实测与实测参考置空；未接入现场实时 SCADA，不等同生产实时预测。'
        : '预测试算：仅在固定历史验证切片校验通过后展示可携带主力推理；后备试算明确降级，不冒称主力结果。'
    $('foot').textContent = state.mode === 'replay'
      ? `共同完整日 ${state.dates.length} 天 · 仅验证窗 · 未读取测试集`
      : '本机 WindDesk 服务 · 历史/实时分离 · 演示仅遮罩显示'
  }

  function indexHeatCells() {
    state.heatByHour = new Map()
    state.litHeat = []
    state.hoverIdx = -1
    $('matrix').querySelectorAll('.heat i[data-h]').forEach(cell => {
      const h = Number(cell.dataset.h)
      const list = state.heatByHour.get(h)
      if (list) list.push(cell)
      else state.heatByHour.set(h, [cell])
    })
  }

  function renderMatrix() {
    if (!state.replay || state.mode !== 'replay') {
      const values = state.series.find(s => !s.hidden)?.values || []
      if (!values.length) {
        $('matrix').innerHTML = '<div class="row"><h2>逐小时误差矩阵' + micro('HOURLY ERROR') + '</h2><span class="status">等待回放</span></div><p>切换“验证回放”查看验证日逐小时绝对误差热力图。</p>'
        return
      }
      const max = Math.max(1, ...values.map(Math.abs))
      let html = '<div class="row"><h2>逐小时功率热力' + micro('HOURLY POWER MATRIX') + '</h2><div class="legend">0<i></i>' + fmt(max, 1) + ' MW</div></div><div class="heat"><span></span>'
      for (let h = 0; h < 24; h += 3) html += '<span class="tick">' + pad(h) + '</span>'
      html += '<span>当前</span>'
      values.slice(0, 24).forEach((v, h) => {
        const t = Math.max(0, Math.min(2.99, Math.abs(Number(v) || 0) / max * 2.99))
        html += `<i data-h="${h}" title="${esc(hour(h))} ${fmt(v, 2)} MW" style="--cell:${cellColor(t)}"></i>`
      })
      html += '</div><p id="read">悬停色块查看逐小时数值</p>'
      $('matrix').innerHTML = html
      indexHeatCells()
      return
    }
    const dates = Object.keys(state.replay).sort().filter(d => d <= (state.date || '9999')).slice(-7)
    const rowSample = state.replay[state.date]
    const keys = Object.keys(rowSample?.curves || {})
    const key = state.algo !== 'all' && keys.includes(state.algo) ? state.algo : keys[0]
    if (!key || !dates.length) {
      $('matrix').innerHTML = '<div class="row"><h2>逐小时误差矩阵' + micro('HOURLY ERROR') + '</h2><span class="status">暂无</span></div>'
      return
    }
    const rows = dates.map(d => ({
      label: d.slice(5),
      values: state.replay[d].curves[key].map((v, i) => Math.abs(v - state.replay[d].actual[i])),
    }))
    const top = Math.max(1, ...rows.flatMap(r => r.values))
    let html = `<div class="row"><h2>${esc(curveNames[key] || key)} · 逐小时绝对误差${micro('HOURLY ABS ERROR')}</h2><div class="legend">0<i></i>${fmt(top, 1)} MW</div></div><div class="heat"><span></span>`
    for (let h = 0; h < 24; h += 3) html += `<span class="tick">${pad(h)}</span>`
    for (const row of rows) {
      html += `<span>${esc(row.label)}</span>`
      row.values.forEach((v, h) => {
        const t = Math.max(0, Math.min(2.99, (Number(v) || 0) / top * 2.99))
        html += `<i data-h="${h}" data-info="${esc(row.label + ' ' + hour(h) + ' · ' + fmt(v, 2) + ' MW')}" title="${esc(row.label + ' ' + hour(h) + ' ' + fmt(v, 2) + ' MW')}" style="--cell:${cellColor(t)}"></i>`
      })
    }
    html += '</div><p id="read">最近 ' + rows.length + ' 个验证日 · 点击/悬停色块查看小时绝对误差 · 单位 MW</p>'
    $('matrix').innerHTML = html
    indexHeatCells()
    const grid = $('matrix').querySelector('.heat')
    grid.onpointermove = grid.onpointerdown = event => {
      if (event.target.dataset.info) $('read').textContent = event.target.dataset.info
    }
    grid.onpointerleave = () => { $('read').textContent = '最近 ' + rows.length + ' 个验证日 · 点击/悬停色块查看小时绝对误差 · 单位 MW' }
  }

  function renderHeader() {
    const info = taskInfo(state.task)
    document.querySelectorAll('#nav button[data-task]').forEach(btn => btn.className = btn.dataset.task === state.task ? 'on' : '')
    const fullConsole = document.querySelector('#nav a#fullConsoleLink')
    if (fullConsole) fullConsole.className = ''
    const station = state.workspace?.demo ? '示范风电场' : (state.workspace?.station || '本机工作区')
    $('mission').innerHTML = `TASK <b>${esc(info.label)}</b>　·　${state.mode === 'replay' ? '验证目标日' : '试算目标日'} <b>${esc(state.date || '—')}</b>` +
      (state.workspace?.demo ? '　·　' + esc(station) : '')
    const portable = currentResultView()?.result || null
    const liveResult = Boolean(portable && (portable.mode === 'portable_db_free_simulated_live_issue' || portable.issue_at))
    const degrade = state.mode === 'run' && !portable && !state.output
    const badgeText = state.error ? '本地服务异常' : state.mode === 'replay'
      ? (state.loadingReplay ? '载入验证回放…' : '验证回放 · 冻结历史')
      : portable ? (liveResult ? '模拟实时起报完成 · 未来 24 步' : '可携带主力推理完成')
      : state.output ? '轻量 GFS 后备 · 降级' : degrade ? '降级 · 未就绪' : '预测试算'
    $('badge').className = 'badge ' + (state.error || (state.mode === 'run' && !portable && !state.output) ? 'warn' : '')
    $('badge').textContent = badgeText
  }

  function render() {
    if (!state.catalogError && !state.catalog) state.loading = true
    $('error').hidden = !state.error
    $('error').textContent = state.error || ''
    renderHeader()
    renderControls()
    renderStation()
    renderCenter()
    renderRight()
    renderLeftBottom()
    renderMatrix()
  }

  // ---- unified WindDesk client bridge ----
  const embeddedFrame = window.parent !== window
  const cockpitUiButtons = Array.from(document.querySelectorAll('#cockpitUiSwitch button[data-ui-choice]'))
  function setCockpitUiState(ui) {
    for (const button of cockpitUiButtons) {
      const active = button.dataset.uiChoice === (ui === 'classic' ? 'classic' : 'atlas')
      button.setAttribute('aria-pressed', active ? 'true' : 'false')
      button.classList.toggle('on', active)
    }
  }
  const cockpitPrefQueue = {inFlight: false, pending: null}
  async function flushCockpitPreferenceQueue() {
    if (cockpitPrefQueue.inFlight) return
    cockpitPrefQueue.inFlight = true
    try {
      while (cockpitPrefQueue.pending) {
        const payload = cockpitPrefQueue.pending
        cockpitPrefQueue.pending = null
        try {
          const response = await fetch('/api/ui-preference', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload),
            keepalive: true,
          })
          await response.text()
        } catch (e) {}
      }
    } finally {
      cockpitPrefQueue.inFlight = false
      if (cockpitPrefQueue.pending) flushCockpitPreferenceQueue()
    }
  }
  async function saveCockpitPreference(ui, view = 'cockpit') {
    cockpitPrefQueue.pending = {ui, atlas_view: view}
    await flushCockpitPreferenceQueue()
  }
  const fullConsoleLink = document.getElementById('fullConsoleLink')
  if (embeddedFrame) {
    if (fullConsoleLink) {
      fullConsoleLink.addEventListener('click', event => {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
        event.preventDefault()
        parent.postMessage({type: 'winddesk-view', view: 'console'}, location.origin)
      })
    }
    for (const button of cockpitUiButtons) {
      button.addEventListener('click', () => {
        const choice = button.dataset.uiChoice === 'classic' ? 'classic' : 'atlas'
        setCockpitUiState(choice)
        parent.postMessage({type: 'winddesk-ui', ui: choice}, location.origin)
      })
    }
    window.addEventListener('message', event => {
      if (event.origin !== location.origin) return
      const data = event.data || {}
      if (data.type === 'winddesk-ui-state') {
        setCockpitUiState(data.ui)
        if (data.view === 'cockpit' && state.series.length) drawChart()
      }
    })
    try { parent.postMessage({type: 'winddesk-ui-ping'}, location.origin) } catch (e) {}
  } else {
    for (const button of cockpitUiButtons) {
      button.addEventListener('click', async () => {
        const choice = button.dataset.uiChoice === 'classic' ? 'classic' : 'atlas'
        setCockpitUiState(choice)
        if (choice === 'classic') {
          await saveCockpitPreference('classic')
          location.href = '/atlas.html'
        } else {
          await saveCockpitPreference('atlas')
        }
      })
    }
  }

  // ---- events ----
  document.querySelectorAll('#nav button[data-task]').forEach(button => {
    button.onclick = () => selectTask(button.dataset.task)
  })
  $('task') && ($('task').onclick = event => {
    const button = event.target.closest('button')
    if (button && button.value) selectTask(button.value)
  })
  $('algorithm') && ($('algorithm').onclick = event => {
    const button = event.target.closest('button')
    if (!button || !button.value) return
    state.algo = button.value
    if (state.mode === 'run') state.model = button.value
    state.error = ''
    render()
  })
  $('modeSwitch') && ($('modeSwitch').onclick = event => {
    const button = event.target.closest('button[data-mode]')
    if (button) setMode(button.dataset.mode)
  })
  $('choice') && ($('choice').onchange = event => {
    state.date = event.target.value
    state.error = ''
    state.output = null
    render()
  })
  $('days') && ($('days').onclick = event => {
    const button = event.target.closest('button')
    if (button && button.value) setLead(Number(button.value))
  })
  $('prev') && ($('prev').onclick = () => setLead(state.leads.ultra_short - 10))
  $('next') && ($('next').onclick = () => setLead(state.leads.ultra_short + 10))
  let sliderTimer = 0
  $('lead') && ($('lead').oninput = event => {
    const value = event.target.valueAsNumber
    $('duration').textContent = value + ' 分钟'
    event.target.style.setProperty('--position', (value - 10) / 230 * 100 + '%')
    clearTimeout(sliderTimer)
    sliderTimer = setTimeout(() => setLead(value), 140)
  })
  $('refresh') && ($('refresh').onclick = async () => {
    state.error = ''
    await loadCatalog()
    await loadHistory()
    if (state.mode === 'replay') await loadReplay()
    else render()
  })

  async function init() {
    tickClock()
    clockTimer = setInterval(tickClock, 1000)
    try {
      const response = await fetch('/api/workspace')
      if (!response.ok) throw Error('无法读取本机工作区')
      state.workspace = await response.json()
      setupDemoMask(state.workspace)
    } catch (e) {
      state.error = e.message
      render()
      return
    }
    await Promise.all([loadCatalog(), loadHistory()])
    if (state.catalog) {
      const models = modelList()
      state.model = models.find(m => m.role === 'champion')?.id || models[0]?.id || ''
    }
    // Default validation replay gives a complete, honest comparison on first open.
    await loadReplay()
  }
  window.addEventListener('resize', () => { if (state.series.length) drawChart() })
  init().catch(error => {
    state.error = error.message || String(error)
    render()
  })
})()
