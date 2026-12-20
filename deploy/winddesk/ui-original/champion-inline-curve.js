/* Portable inference curve & lead selector renderer for champion-inline.js. */
(() => {
  'use strict'
  const S = window.WindDeskShared

  function renderCurve(ctx, result, leadChoices) {
    if (!result || !S) return ''
    const liveResult = S.isLiveResult(result)
    const map = result.series_by_lead && typeof result.series_by_lead === 'object' ? result.series_by_lead : {}
    const keys = Object.keys(map).sort((a, b) => Number(a) - Number(b))
    let series = result.series || null
    let leadControl = ''
    if (liveResult) {
      series = result.series || series
      const steps = result.live_steps ?? (series?.labels?.length || 24)
      leadControl = `<span class="ci-leadnote">模拟单次起报 · 保留 ${S.esc(steps)} 步（不按提前量拆分）</span>`
    } else if (keys.length) {
      const remembered = leadChoices.get(ctx.key)
      const fallback = result.default_lead ?? result.series?.lead_days ?? result.series?.lead_minutes ?? result.series?.lead ?? keys[0]
      const preferred = remembered !== undefined && keys.includes(String(remembered))
        ? String(remembered) : String(fallback)
      const chosen = keys.includes(preferred) ? preferred : keys[0]
      series = map[chosen] || series
      if (keys.length > 1) {
        leadControl = `<label class="ci-lead">${S.esc(S.leadUnitTitle(ctx.task))}<select id="ciLead" aria-label="可携带推理提前量">` +
          keys.map(key => `<option value="${S.esc(key)}" ${key === chosen ? 'selected' : ''}>${S.esc(S.formatLeadLabel(ctx.task, key))}</option>`).join('') +
          '</select></label>'
      } else {
        leadControl = `<span class="ci-leadnote">${S.esc(S.leadUnitTitle(ctx.task))} ${S.esc(S.formatLeadLabel(ctx.task, keys[0]))}</span>`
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
    const energy = S.energyFromSeries(series, finite)
    const peak = Math.max(...finite)
    return `<div class="ci-curve" aria-label="可携带推理曲线">
      <div class="ci-curve-head"><b>${liveResult ? '模拟实时起报曲线' : '可携带推理曲线'}</b>${leadControl}<span class="ci-leadnote">峰值 ${S.fmt(peak, 2)} MW · 电量 ${S.fmt(energy, 1)} MWh · ${labels.length} 点</span></div>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="可携带推理曲线 ${labels.length} 点">
        <path d="M${left} ${top}H${W - right}M${left} ${H - bottom}H${W - right}" stroke="currentColor" opacity=".16" fill="none"/>
        <text x="${left - 8}" y="${top + 4}" text-anchor="end">${S.fmt(high, 1)}</text>
        <text x="${left - 8}" y="${H - bottom + 4}" text-anchor="end">${S.fmt(low, 1)}</text>
        <text x="${left}" y="${H - 7}">${S.esc(labels[0])}</text>
        <text x="${W - right}" y="${H - 7}" text-anchor="end">${S.esc(labels.at(-1))}</text>
        <polyline fill="none" stroke="var(--accent, #1561ce)" stroke-width="2.4" stroke-linejoin="round" points="${points}"/>
      </svg>
    </div>`
  }

  window.WindDeskChampionCurve = {renderCurve}
})()
