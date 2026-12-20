/* Unified WindDesk client bridge for the three-column cockpit view.
 * Handles embedded iframe postMessage sync and standalone preference queue. */
(() => {
  'use strict'

  function initBridge({onVisible}) {
    const embeddedFrame = window.parent !== window
    const cockpitUiButtons = Array.from(document.querySelectorAll('#cockpitUiSwitch button[data-ui-choice]'))

    function setCockpitUiState(ui) {
      for (const button of cockpitUiButtons) {
        const active = button.dataset.uiChoice === (ui === 'classic' ? 'classic' : 'atlas')
        button.setAttribute('aria-pressed', active ? 'true' : 'false')
        button.classList.toggle('on', active)
      }
    }

    const prefQueue = {inFlight: false, pending: null}
    async function flushPreferenceQueue() {
      if (prefQueue.inFlight) return
      prefQueue.inFlight = true
      try {
        while (prefQueue.pending) {
          const payload = prefQueue.pending
          prefQueue.pending = null
          try {
            const response = await fetch('/api/ui-preference', {
              method: 'POST',
              headers: {'Content-Type': 'application/json'},
              body: JSON.stringify(payload),
              keepalive: true,
            })
            await response.text()
          } catch (e) {}
        }
      } finally {
        prefQueue.inFlight = false
        if (prefQueue.pending) flushPreferenceQueue()
      }
    }

    async function savePreference(ui, view = 'cockpit') {
      prefQueue.pending = {ui, atlas_view: view}
      await flushPreferenceQueue()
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
          if (data.view === 'cockpit' && onVisible) onVisible()
        }
      })
      try { parent.postMessage({type: 'winddesk-ui-ping'}, location.origin) } catch (e) {}
    } else {
      for (const button of cockpitUiButtons) {
        button.addEventListener('click', async () => {
          const choice = button.dataset.uiChoice === 'classic' ? 'classic' : 'atlas'
          setCockpitUiState(choice)
          if (choice === 'classic') {
            await savePreference('classic')
            location.href = '/atlas.html'
          } else {
            await savePreference('atlas')
          }
        })
      }
    }
  }

  window.WindDeskCockpitBridge = {initBridge}
})()
