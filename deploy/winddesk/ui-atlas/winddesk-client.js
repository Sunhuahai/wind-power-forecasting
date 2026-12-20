/* Unified WindDesk client bridge.
 *
 * Classic blue-white and black avionics full-console share one DOM and one set
 * of functional scripts, so switching skin never reloads the page or resets
 * the current module, task, inputs, dates, batches, inference jobs or results.
 * The original three-column predictive view lives in a single kept-alive
 * same-origin frame so its own task/date/job/result state also survives view
 * and skin switches. Preferences are persisted by the local sidecar under the
 * active workspace directory (demo and workspace are isolated), not in
 * port-scoped localStorage.
 */
(() => {
  const $ = id => document.getElementById(id)
  const local = location.protocol === 'file:'
  const STORAGE_KEY = 'winddesk-ui-preference-v1'
  const DEFAULT_PREF = {ui: 'classic', atlas_view: 'console'}
  const state = {ui: DEFAULT_PREF.ui, atlasView: DEFAULT_PREF.atlas_view, frameLoaded: false}
  const prefQueue = {inFlight: false, pending: null, seq: 0, appliedSeq: 0, userInteracted: false}
  const isLocalUi = protocol => protocol === 'file:'

  function normalizePreference(raw) {
    const value = raw && typeof raw === 'object' ? raw : {}
    return {
      ui: value.ui === 'atlas' ? 'atlas' : DEFAULT_PREF.ui,
      atlas_view: value.atlas_view === 'cockpit' ? 'cockpit' : 'console',
    }
  }

  async function loadPreference() {
    if (isLocalUi(location.protocol)) {
      try { return normalizePreference(JSON.parse(localStorage.getItem(STORAGE_KEY) || 'null')) }
      catch (e) { return {...DEFAULT_PREF} }
    }
    try {
      const response = await fetch('/api/ui-preference', {cache: 'no-store'})
      if (response.ok) return normalizePreference(await response.json())
    } catch (e) {}
    return {...DEFAULT_PREF}
  }

  async function flushPreferenceQueue() {
    if (prefQueue.inFlight) return
    prefQueue.inFlight = true
    try {
      while (prefQueue.pending) {
        const job = prefQueue.pending
        prefQueue.pending = null
        try {
          const response = await fetch('/api/ui-preference', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(job.payload),
            keepalive: true,
          })
          await response.text()
          if (response.ok && job.seq > prefQueue.appliedSeq) {
            prefQueue.appliedSeq = job.seq
          }
        } catch (e) {
          // Newer queued preference supersedes any failed write.
        }
      }
    } finally {
      prefQueue.inFlight = false
      if (prefQueue.pending) flushPreferenceQueue()
    }
  }

  function persistPreference() {
    prefQueue.userInteracted = true
    const payload = {ui: state.ui, atlas_view: state.atlasView}
    if (isLocalUi(location.protocol)) {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(payload)) } catch (e) {}
      return
    }
    prefQueue.pending = {payload, seq: ++prefQueue.seq}
    flushPreferenceQueue()
  }

  function updateSwitches() {
    for (const button of document.querySelectorAll('.ui-switch button[data-ui-choice]')) {
      const active = button.dataset.uiChoice === state.ui
      button.setAttribute('aria-pressed', active ? 'true' : 'false')
      button.classList.toggle('on', active)
    }
  }

  function setNavForUi() {
    const nav = $('nav')
    const slot = state.ui === 'classic' ? $('classicNavSlot') : $('waNavSlot')
    if (nav && slot && nav.parentElement !== slot) slot.appendChild(nav)
  }

  const mirrorPairs = [
    ['title', 'classicTitle'],
    ['stationHeader', 'classicStationHeader'],
    ['sourceTag', 'classicSourceTag'],
    ['service', 'classicService'],
  ]
  function syncMirrors() {
    for (const [sourceId, targetId] of mirrorPairs) {
      const source = $(sourceId), target = $(targetId)
      if (!source || !target) continue
      const text = source.textContent || ''
      if (target.textContent !== text) target.textContent = text
    }
  }

  function setCssEnabled(enabled) {
    for (const id of ['atlasScreenCss', 'atlasFullCss']) {
      const link = $(id)
      if (link) link.disabled = !enabled
    }
  }

  function frameTargetOrigin() {
    return location.origin && location.origin !== 'null' ? location.origin : '*'
  }

  function loadCockpitFrame() {
    const frame = $('cockpitFrame')
    if (!frame) return
    if (!frame.getAttribute('src')) {
      frame.addEventListener('load', () => {
        state.frameLoaded = true
        document.body.dataset.cockpitReady = '1'
        sendFrameState()
      })
      frame.setAttribute('src', '/atlas-cockpit.html')
    }
  }

  function sendFrameState() {
    const frame = $('cockpitFrame')
    if (!frame || !frame.contentWindow || !frame.getAttribute('src')) return
    try {
      frame.contentWindow.postMessage({type: 'winddesk-ui-state', ui: state.ui, view: state.atlasView},
        frameTargetOrigin())
    } catch (e) {}
  }

  function setCockpitVisible(visible) {
    const wrap = $('cockpitFrameWrap')
    if (wrap) wrap.hidden = !visible
    document.body.classList.toggle('cockpit-active', Boolean(visible))
  }

  function applyAtlasView(view, opts = {}) {
    state.atlasView = view === 'cockpit' ? 'cockpit' : 'console'
    const cockpit = state.atlasView === 'cockpit' && state.ui === 'atlas'
    if (cockpit) {
      loadCockpitFrame()
      setCockpitVisible(true)
      sendFrameState()
    } else {
      setCockpitVisible(false)
    }
    if (opts.persist) persistPreference()
    window.dispatchEvent(new Event('resize'))
    syncMirrors()
  }

  function applyUi(ui, opts = {}) {
    state.ui = ui === 'classic' ? 'classic' : 'atlas'
    document.body.dataset.ui = state.ui
    document.body.classList.toggle('atlas-full', state.ui === 'atlas')
    document.body.classList.toggle('ui-classic', state.ui === 'classic')
    setCssEnabled(state.ui === 'atlas')
    setNavForUi()
    syncMirrors()
    updateSwitches()
    if (state.ui === 'classic') {
      setCockpitVisible(false)
      if (opts.persist) persistPreference()
      window.dispatchEvent(new Event('resize'))
      return
    }
    if (opts.view) state.atlasView = opts.view === 'cockpit' ? 'cockpit' : 'console'
    applyAtlasView(state.atlasView, {persist: opts.persist})
  }

  function bind() {
    for (const button of document.querySelectorAll('.ui-switch button[data-ui-choice]')) {
      button.addEventListener('click', () => applyUi(button.dataset.uiChoice, {persist: true}))
    }
    const cockpit = $('waCockpit')
    if (cockpit) {
      cockpit.addEventListener('click', event => {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
        event.preventDefault()
        applyAtlasView('cockpit', {persist: true})
      })
    }
    const classicHelp = $('classicHelp')
    if (classicHelp) classicHelp.addEventListener('click', () => {
      const help = $('help')
      if (help) help.click()
    })
    window.addEventListener('message', event => {
      if (event.origin !== location.origin) return
      const data = event.data || {}
      if (data.type === 'winddesk-view' && data.view === 'console') {
        applyAtlasView('console', {persist: true})
      } else if (data.type === 'winddesk-ui' && (data.ui === 'classic' || data.ui === 'atlas')) {
        applyUi(data.ui, {persist: true})
      } else if (data.type === 'winddesk-ui-ping') {
        sendFrameState()
      }
    })
    const observer = new MutationObserver(syncMirrors)
    for (const [sourceId] of mirrorPairs) {
      const source = $(sourceId)
      if (source) observer.observe(source, {childList: true, characterData: true, subtree: true})
    }
    window.addEventListener('hashchange', () => setTimeout(syncMirrors, 30))
    syncMirrors()
  }

  async function init() {
    bind()
    applyUi(DEFAULT_PREF.ui, {showView: false})
    const pref = await loadPreference()
    if (!prefQueue.userInteracted && prefQueue.seq === 0) {
      state.atlasView = pref.atlas_view
      applyUi(pref.ui, {showView: true})
    }
    document.body.dataset.uiReady = '1'
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init)
  else init()
})()
