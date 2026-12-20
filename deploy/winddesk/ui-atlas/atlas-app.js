/* WindDesk WebStyle full-feature shell (black avionics).
 * Reuses the original WindDesk feature scripts/components for every page,
 * dialog, form, export and champion/portable inference operation; this file
 * only supplies the fleet-dashboard chrome, clock, help, masks and polish. */
(() => {
  const $ = id => document.getElementById(id)
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
  const shellState = { aliases: {} }
  let clockEl = null, clockDate = null, clockTime = null

  function populateAliases(workspace) {
    if (!workspace?.demo) return
    shellState.aliases = {}
    Object.keys(workspace.turbines || {}).sort().forEach((id, index) => {
      shellState.aliases[id] = '机组' + String(index + 1).padStart(2, '0')
    })
  }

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
  tickClock()
  setInterval(tickClock, 1000)
  document.addEventListener('visibilitychange', () => { if (!document.hidden) tickClock() })

  function syncChrome() {
    const local = location.protocol === 'file:'
    const badge = $('waBadge')
    if (badge) badge.textContent = local ? '离线预览' : '本地服务 · V1.5'
    const nav = $('nav')
    if (nav) {
      for (const link of nav.querySelectorAll('a')) {
        link.setAttribute('aria-current', link.classList.contains('selected') ? 'page' : 'false')
      }
    }
  }

  // Displayed machine ids are masked (F01 -> 机组01) in demo workspaces; let
  // the turbine archive search match either the displayed alias or the raw id.
  function webstyleShowUnits() {
    const query = $('query').value.trim().toUpperCase()
    const rating = $('rating').value
    const matches = ids.filter(t =>
      (!query || t.toUpperCase().includes(query) || (shellState.aliases[t] || '').toUpperCase().includes(query)) &&
      (!rating || cap(t) === Number(rating)))
    $('unitList').innerHTML = '<p>' + matches.length + ' 台　·　合计 ' + fmt(matches.reduce((s, t) => s + cap(t), 0)) +
      ' MW　·　' + view.stamps[0] + ' 首点　·　' + (savedRun ? savedRun.manifest.version + ' · 批次 #' + savedRun.id : versions[u]) + '</p>' +
      (matches.length ? tableHTML(['机号', '型号', '额定 MW', '预测 MW', '实测 MW', '单机曲线'], matches.map(t => {
        const v = savedRun ? savedRun.actuals[t][0] : u ? samples[t].a[times.indexOf(view.d + ' ' + view.h)][0] : days[view.d].a[t][0]
        return ['<b>' + t + '</b>', 'GW191/' + config.turbines[t], fmt(cap(t)), fmt(view.rows[ids.indexOf(t)][0]),
          fmt(v == null ? null : v / (!savedRun && u ? 1000 : 1)), '<button data-unit="' + t + '">查看预测 →</button>']
      })) : '没有匹配的机组')
  }

  // import.js starts mode(task) and immediately opens the browser trial dialog;
  // wait for the mode switch to finish before validating the feature batch.
  let pendingMode = null
  const originalMode = window.mode
  const originalShowBatch = window.showBatch
  if (typeof originalMode === 'function' && typeof originalShowBatch === 'function') {
    window.mode = function () {
      const promise = originalMode.apply(this, arguments)
      pendingMode = promise || null
      Promise.resolve(promise).catch(() => {}).finally(() => { if (pendingMode === promise) pendingMode = null })
      return promise
    }
    window.showBatch = function (obj, el) {
      if (pendingMode && el && el.id === 'rawGraph') {
        const wait = pendingMode
        wait.then(() => {
          try { originalShowBatch.call(window, obj, el) }
          catch (error) { if (el) el.textContent = '试算失败 · ' + error.message }
        })
        return
      }
      return originalShowBatch.apply(this, arguments)
    }
  }

  function bindUnitArchive() {
    const query = $('query')
    const rating = $('rating')
    if (query) query.oninput = webstyleShowUnits
    if (rating) rating.onchange = webstyleShowUnits
    if (typeof window.showUnits === 'function') window.showUnits = webstyleShowUnits
  }

  function showHelp() {
    const html = `<h1>使用说明 <small class="micro">WIND ATLAS · FULL CONSOLE</small></h1>
      <p>统一 WindDesk 客户端在同一本机 WindDesk 1.5 服务、模型目录、数据、权限与批次库上提供经典蓝白与风迹黑色界面，可在顶栏“风迹航电 / WindDesk 经典”之间即时切换且保留当前页面、任务、输入、日期、批次、进行中推理与已运行结果；不依赖重启或跳回旧页面。</p>
      <h2>建议用这三步评审</h2>
      <p>① 在“功率预测”选择任务/日期/小时与预测对象、方案，查看主曲线、指标与逐点明细，并导出 CSV；点击下游机组卡片或“风机管理”可切换逐机曲线。② 在“快速预测”一键预测或用“自选时间与模型”新建本机批次，再到“批次对比”按任务/日期/版本筛选并叠加最多四个批次，导出 Excel。③ 在“模型管理”查看独立引擎与浏览器试用模型，在“数据管理”检查 CSV 导入、质检报告、特征生成、输入下载和浏览器试算，在“系统设置”保存偏好并备份/还原本机工作区。</p>
      <h2>综合驾驶舱 · 功率预测</h2>
      <p>“综合驾驶舱 / 功率预测”提供超短期与日前历史回放、机组对象选择、预测方案、逐点明细、CSV 导出、机组总览与逐机曲线。可切换内置历史回放或本机预测批次，查看批次详情/逐点快照、导出 Excel 并进入批次对比。</p>
      <p>顶栏“航电三栏主视图”可随时打开恢复的原风迹黑色航电三栏预测主视图：日前/超短期/中期七日任务、验证回放与提前量控制、三栏仪表、风速/误差热力图及可携带推理曲线；两个视图共用同一黑色主题与本机服务，不跳回蓝白界面。</p>
      <h2>快速预测与本机批次</h2>
      <p>“快速预测”可一键试算或自选时间与模型新建预测；运行过程显示分阶段进度并写入本机批次库。批次对比支持任务/日期/版本筛选、最多四个批次叠加曲线、同口径 MAE/RMSE/Bias 与 Excel 导出。</p>
      <h2>冠军模型面板（新增算法 / 气象 / 可信度 / 推荐）</h2>
      <p>原位“主力模型与可信度”面板提供 V7 超短期 / V38 日前 / V33 中期的主力/基线/对照/后备选择、独立历史校准与达标频率、前向推荐差值、验证输入切片就绪状态、七源气象采集账本摘要、固定验证日与 V7 模拟实时起报（历史逐机 SCADA+NWP，无未来实测）切换及可携带无库推理曲线。固定验证可切换全部已输出提前量并复用同一次计算结果；模拟单次起报保留 24 步；界面显示的“导出时验证最大差”为导出制品参考值而非本次独立实测，缺值显示 —。</p>
      <h2>自动运行 · 广西考核</h2>
      <p>“自动运行”支持模拟时钟/本机目录监测、每刻钟超短期、日前次日预测、R4 扩展模式、启动/暂停/重试/确认告警、运行日志及驾驶舱跟随新批次。“广西考核”按目标日重新计算考核分、分项电量与月内记录，并支持限电修正输入。</p>
      <h2>双目标验证 · 整月验证 · 模型评估</h2>
      <p>三页提供固定历史窗口的按日配对审核、R4/R5/基线/候选对比、时段筛选、单价敏感性折算、逐日图表、日明细弹窗和 CSV 导出；结论均标注仅研究评审，不代表正式结算或盲测。</p>
      <h2>风机管理 · 数据管理 · 模型管理</h2>
      <p>“风机管理”支持机号搜索、容量筛选与逐机曲线；“数据管理”支持 CSV 批量导入（SCADA/GFS）、数据质检报告与目录导出、自动对齐生成特征、下载输入 JSON、浏览器试算及保存预测；“模型管理”支持独立引擎模型导入/导出/设为默认及浏览器历史模型试用。</p>
      <h2>系统设置 · 备份恢复 · 帮助</h2>
      <p>“系统设置”保存工作台偏好，提供立即备份、备份列表、还原（先自动备份）与备份并退出；本机环境与文档入口保留。演示工作区仅对显示遮罩站名、机号和坐标，内部台账与 API 数据不变。</p>
      <h2>数据边界</h2>
      <p>仅使用 validation 验证窗与已授权可携带制品，test_unlocked=false；不读取测试集。原生 10 分钟口径为研究代理，非正式 15 分钟场站考核；未接入生产实时 SCADA，模拟实时起报不使用未来实测。</p>`
    if (typeof window.modal === 'function') window.modal(html)
    else {
      const dialog = $('modal'), body = $('body')
      if (body) body.innerHTML = html
      if (dialog?.showModal) dialog.showModal()
    }
  }

  function bindChrome() {
    bindUnitArchive()
    const help = $('help')
    if (help) {
      const classicHelp = help.onclick
      help.onclick = () => {
        if (document.body.dataset.ui === 'classic' && typeof classicHelp === 'function') {
          return classicHelp.call(help)
        }
        return showHelp()
      }
    }
    const refresh = $('waRefresh')
    if (refresh) refresh.onclick = () => location.reload()
    const full = $('waFull')
    if (full) full.onclick = async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen()
        else await document.documentElement.requestFullscreen()
      } catch {}
    }
    window.addEventListener('hashchange', () => { setTimeout(syncChrome, 20) })
    const nav = $('nav')
    if (nav) {
      const observer = new MutationObserver(() => { syncChrome() })
      observer.observe(nav, { childList: true })
    }
  }

  async function initShell() {
    bindChrome()
    syncChrome()
    try {
      const response = await fetch('/api/workspace')
      if (response.ok) populateAliases(await response.json())
    } catch {}
    try {
      const response = await fetch('/api/atlas', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'champions' }),
      })
      if (response.ok) {
        const catalog = await response.json()
        const badge = $('waBadge')
        if (badge && catalog?.portable && !catalog.degraded_runtime) badge.textContent = '本地服务 · 冠军模型就绪'
      }
    } catch {}
    setTimeout(syncChrome, 120)
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initShell)
  else initShell()
})()
