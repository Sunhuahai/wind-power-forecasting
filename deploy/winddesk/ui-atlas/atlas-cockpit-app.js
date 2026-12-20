/* WindDesk 1.5 风迹航电三栏预测主视图 orchestrator.
 *
 * Shared utilities live in ui-shared/winddesk-shared.js. View rendering is
 * decomposed by responsibility into:
 * - atlas-cockpit-charts.js (station dial, SVG curve, legend, heatmap matrix)
 * - atlas-cockpit-panels.js (header, controls, summary, trust/degrade panel)
 * - atlas-cockpit-bridge.js (embedded postMessage & standalone preference sync)
 */
(() => {
  const S = window.WindDeskShared
  const $ = id => document.getElementById(id)
  if (!S) return

  const {mean, pad2, hour} = S
  window.hour = hour
  window.pad = pad2
  window.mean = mean
  window.$ = $

  const state = {
    task: 'day_ahead', mode: 'replay', algo: 'all', model: '',
    date: '', dates: [], replay: null, loadingReplay: false,
    leads: {ultra_short: 60, medium_term: 4},
    workspace: null, catalog: null, catalogError: '',
    output: null, outputs: {}, contexts: new Map(), leadChoices: new Map(), history: [], job: null, jobTimer: 0,
    error: '', notice: '', series: [], labels: [], chart: null,
    mask: {active: false, station: '', map: {}, patterns: [], observer: null},
    replaySeq: 0, cursor: null, hoverIdx: -1, heatByHour: new Map(), litHeat: [], tipWidths: new Map(),
  }
  const masker = S.createDemoMasker(state.mask)
  const api = (params, timeout = 30000) => S.atlasApi(params, timeout, '本地推理任务等待超时，可稍后查看本机批次')

  const taskInfo = id => S.taskMeta(id, state.catalog)
  const modelList = (task = state.task) => state.catalog?.models?.[task]?.models || []
  const selectedModel = () => modelList().find(m => m.id === state.model) || modelList().find(m => m.role === 'champion') || modelList()[0] || null
  const portableFor = (task = state.task) => state.catalog?.portable?.[task] || {}
  const liveIssueFor = (task = state.task) => task === 'ultra_short' ? (state.catalog?.portable?.[task]?.live_issue || null) : null
  const inputStatusFor = (task = state.task) => state.catalog?.inputs?.[task] || {}
  const recallFor = (task = state.task) => state.catalog?.recommendations?.[task] || null

  function liveModeFor(task = state.task) {
    const live = liveIssueFor(task)
    return Boolean(task === 'ultra_short' && live && live.target_day === state.date)
  }
  function contextKey() {
    const model = selectedModel()
    return S.contextKeyFor({task: state.task, modelId: model?.id || '', targetDay: state.date || '', liveMode: liveModeFor()})
  }
  function currentSubmission() { return state.contexts.get(contextKey()) || null }
  function currentResultView() { return S.resolveResultView(currentSubmission(), contextKey(), state.leadChoices) }
  function currentLead() {
    if (state.task === 'ultra_short') return Number(state.leads.ultra_short || 60)
    if (state.task === 'medium_term') return Number(state.leads.medium_term || 4)
    return 1
  }
  function decisionFor(model) {
    return S.evaluateModelDecision({
      model,
      portable: portableFor(),
      live: liveIssueFor(),
      liveMode: liveModeFor(),
      targetDay: state.date,
      input: inputStatusFor(),
      requireModelAvailable: true,
    })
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

  function syncDate(preferPortable = false) {
    let dates
    if (state.mode === 'replay') dates = state.replay ? Object.keys(state.replay).sort() : []
    else {
      const portable = portableFor()
      const live = liveIssueFor()
      const fixed = portable?.available && portable.target_day ? [portable.target_day] : []
      const liveDays = live?.target_day && !fixed.includes(live.target_day) ? [live.target_day] : []
      const prefix = [...fixed, ...liveDays]
      dates = prefix.length ? [...prefix, ...dateRange(state.task).filter(d => !prefix.includes(d))] : dateRange(state.task)
    }
    state.dates = dates
    if (!dates.length) { state.date = ''; return }
    if (preferPortable && state.mode === 'run' && portableFor().available && portableFor().target_day) {
      state.date = portableFor().target_day
    } else if (!dates.includes(state.date)) {
      state.date = dates[dates.length - 1]
    }
  }

  const jobs = S.createJobManager({contexts: state.contexts, api, onUpdate: render})

  async function startPortable() {
    const model = selectedModel()
    const portable = portableFor()
    const live = liveIssueFor()
    const liveMode = Boolean(model && model.role === 'champion' && model.available && portable.available && live && live.target_day === state.date)
    const key = contextKey()
    if (!model || model.role !== 'champion') {
      jobs.fail(key, {task: state.task, modelId: model?.id || '', targetDay: state.date, liveMode, message: '请选择主力模型后再运行可携带推理'})
      return
    }
    if (!portable.available || (portable.target_day !== state.date && !liveMode)) {
      jobs.fail(key, {
        task: state.task, modelId: model.id, targetDay: state.date, liveMode,
        message: portable.available
          ? `可携带制品覆盖 ${portable.target_day || '未知日期'}${live ? ' / 模拟起报 ' + live.target_day : ''}，当前目标日未导出输入切片`
          : (portable.reason || '尚未导出自有可信权重与变换制品'),
      })
      return
    }
    state.error = ''
    state.notice = ''
    await jobs.submit({key, task: state.task, modelId: model.id, targetDay: state.date, liveMode})
  }

  async function runDemo() {
    state.error = ''
    state.notice = '正在运行本机轻量 GFS 后备试算（非主力模型）…'
    render()
    try {
      state.output = await api({action: 'demo'}, 90000)
      state.notice = '轻量后备试算完成；未调用主力模型。'
    } catch (e) { state.error = e.message; state.notice = '' }
    render()
  }

  async function importRequest(fileInput) {
    const picked = fileInput.files[0]
    if (!picked) return
    fileInput.value = ''
    if (picked.size > 30000) { state.error = '请选择采集程序生成的 request.json（小于 30 KB）'; render(); return }
    try {
      const request = JSON.parse(await picked.text())
      state.output = await api({action: 'run', request}, 90000)
      state.error = ''
      state.notice = ''
    } catch (e) { state.error = '气象文件格式或试算无效：' + e.message }
    render()
  }

  async function readBatch(value) {
    if (!value) return
    try {
      const out = await api({action: 'read', id: Number(value)})
      state.task = 'day_ahead'
      state.mode = 'run'
      state.algo = selectedModel()?.id || 'all'
      state.output = {output: out}
      state.contexts.clear()
      state.leadChoices.clear()
      state.error = ''
      state.notice = '已读取本机历史批次；不改变验证冻结数据。'
      syncDate()
    } catch (e) { state.error = e.message }
    render()
  }

  const charts = window.WindDeskCockpitCharts.createCharts({
    state, taskInfo, currentLead, currentResultView, modelList,
  })
  const panels = window.WindDeskCockpitPanels.createPanels({
    state, taskInfo, modelList, selectedModel, portableFor, liveIssueFor,
    inputStatusFor, recallFor, currentSubmission, currentResultView,
    currentLead, contextKey, decisionFor,
    onRender: render,
    onStartPortable: startPortable,
    onRunDemo: runDemo,
    onImportRequest: importRequest,
    onReadBatch: readBatch,
  })

  function render() {
    $('error').hidden = !state.error
    $('error').textContent = state.error || ''
    panels.renderHeader()
    panels.renderControls()
    charts.renderStation()
    charts.renderCenter(render)
    panels.renderRight()
    panels.renderLeftBottom()
    charts.renderMatrix()
  }

  async function loadReplay() {
    if (!taskInfo(state.task)) return
    const seq = ++state.replaySeq
    state.loadingReplay = true
    panels.renderHeader()
    panels.renderControls()
    $('title').textContent = taskInfo(state.task).label + '验证回放'
    try {
      const data = await api({action: 'replay', task: taskInfo(state.task).replayTask, lead: Number(currentLead())})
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
      state.catalog = await api({action: 'champions'})
      state.catalogError = ''
      const models = modelList()
      if (!models.some(m => m.id === state.model)) state.model = models.find(m => m.role === 'champion')?.id || models[0]?.id || ''
    } catch (e) { state.catalogError = e.message }
  }

  async function loadHistory() {
    try { state.history = await api({action: 'list'}) } catch { state.history = [] }
  }

  async function selectTask(task) {
    if (!S.DEFAULT_TASKS[task]) return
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

  charts.bindPlot()
  window.WindDeskCockpitBridge.initBridge({
    onVisible: () => { if (state.series.length) charts.drawChart() },
  })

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
    setInterval(tickClock, 1000)
    try {
      const response = await fetch('/api/workspace')
      if (!response.ok) throw Error('无法读取本机工作区')
      state.workspace = await response.json()
      masker.setup(state.workspace)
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
    await loadReplay()
  }
  window.addEventListener('resize', () => { if (state.series.length) charts.drawChart() })
  init().catch(error => {
    state.error = error.message || String(error)
    render()
  })
})()
