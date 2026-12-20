/* Header, controls, left summary and right trust/degradation panels for the
 * WindDesk three-column cockpit view. */
(() => {
  'use strict'
  const S = window.WindDeskShared
  const $ = id => document.getElementById(id)

  function createPanels(ctx) {
    const {
      state, taskInfo, modelList, selectedModel, portableFor, liveIssueFor,
      inputStatusFor, recallFor, currentSubmission, currentResultView,
      currentLead, contextKey, decisionFor, onRender, onStartPortable, onRunDemo,
      onImportRequest, onReadBatch,
    } = ctx
    const {esc, fmt, mean, DEFAULT_TASKS, ROLE_LABELS, curveLabel, formatLeadLabel, referenceDiffText, confidenceText} = S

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
        const row = state.replay?.[state.date]
        const curveKeys = row ? Object.keys(row.curves || {}) : []
        return [['all', '全部对比'], ...curveKeys.map(k => [k, curveLabel(k, state.catalog)])]
      }
      return modelList().map(m => [m.id, m.name + ' · ' + (ROLE_LABELS[m.role] || m.role)])
    }

    function renderControls() {
      switches('task', Object.keys(DEFAULT_TASKS).map(k => [k, taskInfo(k).label]), state.task)
      const leadBox = $('leadBox')
      leadBox.hidden = state.mode !== 'replay' || state.task === 'day_ahead'
      if (!leadBox.hidden) {
        if (state.task === 'medium_term') {
          $('days').hidden = false
          $('minutes').hidden = true
          switches('days', Array.from({length: 7}, (_, i) => [String(i + 1), 'D+' + (i + 1)]), String(currentLead()))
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

    function renderLeftBottom() {
      const info = taskInfo(state.task)
      if (state.mode === 'replay' && state.replay) {
        const dates = Object.keys(state.replay).sort()
        const row = state.replay[state.date]
        const keys = row ? Object.keys(row.curves || {}) : []
        let html = `<div class="row"><h2>验证期日均准确率${micro('VALIDATION MEAN')}</h2><span class="status">${dates.length} 日</span></div><p>${esc(info.label)} · 提前${state.task === 'medium_term' ? '日 ' + currentLead() : '量 ' + currentLead() + (state.task === 'ultra_short' ? ' 分钟' : '')}</p>`
        for (const key of keys) {
          const avg = mean(dates.map(d => state.replay[d]?.scores?.[key]).filter(Number.isFinite))
          html += bar(curveLabel(key, state.catalog), avg.toFixed(2) + '%', avg / 100)
        }
        if (row) {
          for (const key of keys) {
            const mae = mean(row.curves[key].map((v, i) => Math.abs(v - row.actual[i])))
            html += `<div class="source"><strong>${esc(curveLabel(key, state.catalog))} · 当日 MAE</strong><b>${mae.toFixed(2)} MW</b></div>`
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
      const resultIsLive = S.isLiveResult(currentResult)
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
      list += `<div class="source"><strong>历史达标频率</strong><span>${esc(confidenceText(cal, {longUnit: true}))}</span></div>`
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
          ? '当前为模拟实时起报：历史逐机 SCADA+NWP 因果输入构建到未来 24 步，起报后实测/参考均置空；未接入现场实时 SCADA，不等同于生产实时预测。'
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
      if (infer) infer.onclick = onStartPortable
      const leadSelect = $('inferLead')
      if (leadSelect) leadSelect.onchange = () => {
        state.leadChoices.set(contextKey(), leadSelect.value)
        onRender()
      }
      const demo = $('runDemo')
      if (demo) demo.onclick = onRunDemo
      const imp = $('runImport'), file = $('runFile')
      if (imp && file) {
        imp.onclick = () => file.click()
        file.onchange = () => onImportRequest(file)
      }
      const select = $('batchSelect')
      if (select) {
        select.onchange = () => onReadBatch(select.value)
      }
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
      const liveResult = S.isLiveResult(portable)
      const degrade = state.mode === 'run' && !portable && !state.output
      const badgeText = state.error ? '本地服务异常' : state.mode === 'replay'
        ? (state.loadingReplay ? '载入验证回放…' : '验证回放 · 冻结历史')
        : portable ? (liveResult ? '模拟实时起报完成 · 未来 24 步' : '可携带主力推理完成')
        : state.output ? '轻量 GFS 后备 · 降级' : degrade ? '降级 · 未就绪' : '预测试算'
      $('badge').className = 'badge ' + (state.error || (state.mode === 'run' && !portable && !state.output) ? 'warn' : '')
      $('badge').textContent = badgeText
    }

    return {renderHeader, renderControls, renderLeftBottom, renderRight}
  }

  window.WindDeskCockpitPanels = {createPanels}
})()
