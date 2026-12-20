/* Chart, station dial, stats, legend and heatmap matrix rendering for the
 * WindDesk three-column cockpit view. */
(() => {
  'use strict'
  const S = window.WindDeskShared
  const $ = id => document.getElementById(id)

  function createCharts(ctx) {
    const {state, taskInfo, currentLead, currentResultView, modelList} = ctx
    const {esc, fmt, mean, pad2, hour, ROLE_LABELS, curveLabel, curveColor, energyFromSeries, formatLeadLabel, referenceDiffText} = S
    let width = 0, height = 0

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
      if (!values || values.length < 24) values = Array.from({length: 24}, (_, i) => values?.[i % values.length] ?? null)
      const hourly = Array.from({length: 24}, (_, i) => {
        if (values.length === 24) return Number(values[i])
        const a = Math.floor(i * values.length / 24), b = Math.floor((i + 1) * values.length / 24)
        const part = values.slice(a, Math.max(a + 1, b)).map(Number).filter(Number.isFinite)
        return part.length ? mean(part) : null
      })
      const peak = Math.max(...hourly.filter(Number.isFinite))
      const peakHour = hourly.indexOf(peak)
      $('scope').innerHTML = (state.mode === 'replay' ? '验证回放场站' : '预测试算场站') +
        '<span class="reading">' + (Number.isFinite(peak) ? peak.toFixed(2) + ' <small>MW</small><em>' + hour(peakHour) + ' 峰值</em>' : '—') + '</span>'
      $('windDial').innerHTML = windClock(hourly)
      $('siteInfo').innerHTML = pair('展示时长', '24 h') + pair('曲线间隔', '1 h') +
        pair('评分间隔', '10 min') + pair('数据来源', state.mode === 'replay' ? '历史验证回放' : '本机试算') +
        pair('实时 SCADA', '未接入')
      $('desc').textContent = state.mode === 'replay'
        ? `${info.label}授权验证窗 · 冻结共同完整日与逐小时功率 · 非实时预测`
        : `${info.label}本机试算 · 固定历史验证切片或轻量 GFS 后备 · 不读取未来实测`
    }

    function prepareSeriesReplay() {
      const row = state.replay?.[state.date]
      if (!row) return {labels: [], series: []}
      const labels = Array.from({length: row.actual.length}, (_, i) => hour(i))
      const keys = Object.keys(row.curves || {}).filter(k => state.algo === 'all' || k === state.algo)
      const series = [{label: '实测', values: row.actual, color: '#FFFFFF', dash: false, fill: true, key: 'actual'}]
      keys.forEach((key, idx) => {
        series.push({
          label: curveLabel(key, state.catalog),
          values: row.curves[key],
          color: curveColor(key, idx),
          dash: idx > 0 && key !== Object.keys(row.curves)[0],
          key,
        })
      })
      return {labels, series, row}
    }

    function prepareSeriesRun() {
      const view = currentResultView()
      const portable = view?.result || null
      if (view?.series) {
        const s = view.series
        const values = s.values_mw || []
        const title = view.live ? '模拟实时起报（未来 24 步）' : '可携带主力推理'
        const portableInfo = {...portable, series: s, leadKeys: view.leadKeys, chosenLead: view.chosenLead, liveSteps: view.liveSteps}
        return {
          labels: s.labels || values.map((_, i) => String(i)),
          series: [{label: title, values, color: '#38BDF8', dash: false, fill: true, key: 'portable'}],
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
        stats.push([`${curveLabel(targetKey, state.catalog) || targetKey || '模型'} · 日准确率`, score == null ? '—' : Number(score).toFixed(2), '%', 'GX PROXY', 100])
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
        const gauge = lim > 0 && Number.isFinite(Number(value))
          ? arcGauge(Math.max(0, Math.min(Number(lim), Number(String(value).replace('—', '0')) || 0)), lim, suffix)
          : ''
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

    function bindPlot() {
      const plot = $('plot')
      if (!plot) return
      plot.onpointermove = handlePlotPointer
      plot.onpointerdown = handlePlotPointer
      plot.onpointerleave = () => {
        for (const cell of state.litHeat) cell.classList.remove('lit')
        state.litHeat = []
        state.hoverIdx = -1
        $('tip').hidden = true
        if (state.cursor) state.cursor.replaceChildren()
      }
    }

    function renderCenter(onRender) {
      const info = taskInfo(state.task)
      const prepared = state.mode === 'replay' ? prepareSeriesReplay() : prepareSeriesRun()
      state.labels = prepared.labels
      state.series = prepared.series
      const row = prepared.row
      const portable = prepared.portable
      const output = prepared.output
      $('models').hidden = state.series.length === 0 && state.mode === 'replay'
      if (state.mode === 'replay') {
        $('title').innerHTML = `${esc(state.date || '—')} ${esc(info.label)}功率回放`
        $('models').innerHTML = row ? Object.keys(row.curves || {}).map(key =>
          `<button type="button" data-model="${esc(key)}" aria-pressed="${state.algo === key}" class="${state.algo === key ? 'on' : ''}"><span>${esc(curveLabel(key, state.catalog))}</span> ${esc(key)}</button>`
        ).join('') : ''
        $('heading').innerHTML = '预测与实测' + micro('HOURLY POWER (MW)')
        $('sub').textContent = row
          ? `目标日 ${state.date} · 十机总功率小时均值 · 实测 / 预测 / 对照 · 提前${state.task === 'medium_term' ? '日 D+' + currentLead() : state.task === 'ultra_short' ? ' ' + currentLead() + ' 分钟' : ' D+1'}`
          : (state.loadingReplay ? '正在读取验证回放…' : '暂无验证回放数据')
        if (!row && !state.loadingReplay) $('title').textContent = `${info.label}验证回放`
      } else if (portable) {
        const liveResult = S.isLiveResult(portable)
        $('title').innerHTML = `${esc(portable.target_day || state.date)} ${esc(info.label)}${liveResult ? '模拟实时起报' : '可携带推理'}`
        $('models').innerHTML = modelList().map(m =>
          `<button type="button" data-model="${esc(m.id)}" aria-pressed="${state.algo === m.id}" class="${state.algo === m.id ? 'on' : ''}"><span>${esc(m.name)}</span> ${ROLE_LABELS[m.role] || ''}</button>`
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
          `<button type="button" data-model="${esc(m.id)}" aria-pressed="${state.algo === m.id}" class="${state.algo === m.id ? 'on' : ''}"><span>${esc(m.name)}</span> ${ROLE_LABELS[m.role] || ''}</button>`
        ).join('')
        $('heading').innerHTML = '轻量 GFS 后备试算' + micro('FALLBACK / DEGRADED')
        $('sub').textContent = `北京时间接收 ${String(output.received_at || '').slice(0, 16).replace('T', ' ')} · 十机合计小时均值 · 未调用主力模型`
      } else {
        $('title').innerHTML = `${esc(info.label)}${state.mode === 'replay' ? '验证回放' : '预测试算'}`
        $('models').innerHTML = modelList().map(m =>
          `<button type="button" data-model="${esc(m.id)}" aria-pressed="${state.algo === m.id}" class="${state.algo === m.id ? 'on' : ''}"><span>${esc(m.name)}</span> ${ROLE_LABELS[m.role] || ''}</button>`
        ).join('')
        $('heading').innerHTML = '等待本地数据' + micro('READY')
        $('sub').textContent = state.mode === 'replay'
          ? (state.loadingReplay ? '正在读取验证回放…' : '选择任务与提前量加载冻结验证曲线')
          : '验证目标日切片或轻量 GFS 示例就绪后可运行；不会伪造实时或主力预测。'
      }
      $('models').querySelectorAll('button').forEach(button => {
        button.onclick = () => {
          if (state.mode === 'replay') { state.algo = button.dataset.model; onRender() }
          else {
            state.algo = button.dataset.model
            state.model = button.dataset.model
            state.error = ''
            onRender()
          }
        }
      })
      renderStats()
      renderLegend()
      drawChart()
      const resultLive = Boolean(state.mode === 'run' && portable && S.isLiveResult(portable))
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
        for (let h = 0; h < 24; h += 3) html += '<span class="tick">' + pad2(h) + '</span>'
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
      let html = `<div class="row"><h2>${esc(curveLabel(key, state.catalog))} · 逐小时绝对误差${micro('HOURLY ABS ERROR')}</h2><div class="legend">0<i></i>${fmt(top, 1)} MW</div></div><div class="heat"><span></span>`
      for (let h = 0; h < 24; h += 3) html += `<span class="tick">${pad2(h)}</span>`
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

    return {renderStation, renderCenter, drawChart, renderMatrix, bindPlot}
  }

  window.WindDeskCockpitCharts = {createCharts}
})()
