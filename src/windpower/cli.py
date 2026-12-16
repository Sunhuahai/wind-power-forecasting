import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
from typing import Annotated
import typer
from sqlalchemy import text
from alembic import command
from alembic.config import Config
from windpower.db.core import engine, health
app=typer.Typer(no_args_is_help=True,help='广西十机预测实验与 F01 单机工作流；请在项目根目录运行。')

F01_OUTPUT_DIR = Path('artifacts/f01-validation')
F01OutputDir = Annotated[Path, typer.Option(help='审计或模型产物目录；验证回放读取同一目录。')]

def emit(value): typer.echo(json.dumps(value,ensure_ascii=False,indent=2,default=str))
@app.command()
def db_start():
    """使用 Docker Compose 启动 PostgreSQL 18.6。"""
    subprocess.run(['docker','compose','up','-d','--wait','db'],check=True)
@app.command()
def db_init():
    """检查版本并执行 Alembic 迁移。"""
    emit({'postgres':health()});command.upgrade(Config('alembic.ini'),'head')
@app.command()
def db_health():
    emit({'postgres':health()})
@app.command()
def download():
    from windpower.data.ingest import download as dl
    emit({'archive':str(dl())})
@app.command('import-data')
def import_data(site:int=1):
    from windpower.data.ingest import ingest
    emit(ingest(site))
@app.command()
def quality(site:int=1):
    """重新检查 PostgreSQL 中的清洗后数据；源文件问题见 quality_source.json。"""
    with engine().connect() as c:
        result=dict(c.execute(text('''SELECT count(*) AS rows, min(observed_at) AS start,
          max(observed_at) AS end, count(*) FILTER (WHERE power IS NULL) AS null_power,
          count(*) FILTER (WHERE power<0 OR power>1) AS invalid_power
          FROM power_observations WHERE farm_id=:s'''),{'s':site}).mappings().one())
        result['gaps']=c.scalar(text('''SELECT count(*) FROM (
          SELECT observed_at-lag(observed_at) OVER (ORDER BY observed_at) AS delta
          FROM power_observations WHERE farm_id=:s) q WHERE delta <> interval '1 hour' '''),{'s':site})
        result['null_weather']=c.scalar(text('''SELECT count(*) FROM nwp_forecasts WHERE farm_id=:s AND
          (u10 IS NULL OR v10 IS NULL OR u100 IS NULL OR v100 IS NULL)'''),{'s':site})
    if result['rows']==0: raise ValueError('No imported site')
    Path(f'artifacts/site_{site}/quality_db.json').write_text(json.dumps(result,default=str,indent=2))
    emit(result)
@app.command('build-samples')
def build_samples(site:int=1):
    from windpower.features.build import build
    from windpower.models.train import partitions
    parts=partitions(build(site)); counts={k:v.height for k,v in parts.items()}
    for k,v in parts.items(): v.write_parquet(f'artifacts/site_{site}/{k}_samples.parquet')
    emit(counts)
@app.command()
def train(site:int=1):
    from windpower.models.train import train as fit
    emit(fit(site))
@app.command()
def predict(site:int=1):
    """独立测试期逐日起点回放；24 小时输出写入数据库及 CSV。"""
    from windpower.evaluation.run import predict as pred
    emit({'test_samples_per_model':pred(site)})
@app.command()
def forecast(site:int=1,origin:str=typer.Option(...,help='源时间，例如 2013-12-31T00:00:00')):
    """对数据库已有 NWP 的单一起点预测，不要求未来标签。"""
    import joblib
    import numpy as np
    import polars as pl
    from sqlalchemy import select
    from windpower.features.build import build
    from windpower.evaluation.run import latest
    from windpower.db.core import upsert
    from windpower.db.schema import model_runs,predictions
    t=datetime.fromisoformat(origin)
    f=build(site,labeled=False).filter(pl.col('origin')==t)
    if f.height!=24: raise ValueError('Need complete 24h NWP and past power at requested origin')
    for rid in latest(site):
        with engine().connect() as c:run=c.execute(select(model_runs).where(model_runs.c.id==rid)).mappings().one()
        b=joblib.load(run['artifact']);p=np.clip(b['model'].predict(f.select(b['columns']).to_numpy()),0,1)
        result=f.select('origin','valid_at','lead','actual').with_columns(pl.Series('prediction',p))
        rows=[]
        for r in result.iter_rows(named=True):
            if not np.isfinite(r['actual']):r['actual']=None
            rows.append(dict(run_id=rid,**r))
        with engine().begin() as c: upsert(c,predictions,rows)
        result.write_csv(f'artifacts/site_{site}/{rid}_forecast_{t:%Y%m%d}.csv')
    emit({'origin':t,'hours':24,'models':5})
@app.command()
def evaluate(site:int=1):
    from windpower.evaluation.run import evaluate as score
    emit(score(site))
@app.command('run-all')
def run_all(site:int=1):
    """GEFCom2014 历史入口：下载、迁移、导入、训练、测试和报告。"""
    db_init();download();import_data(site);quality(site);build_samples(site);train(site);predict(site);evaluate(site)
    typer.echo(f'报告: artifacts/site_{site}/report.md')
@app.command('run-sites')
def run_sites():
    """GEFCom2014 历史入口：顺序完成全部十个场站并汇总。"""
    import polars as pl
    for site in range(1,11): run_all(site)
    summarize()
@app.command()
def summarize():
    """汇总已完成的十站指标，按有效小时样本数加权。"""
    import polars as pl
    from windpower.evaluation.metrics import pooled_metrics
    all_metrics=pl.concat([pl.read_csv(f'artifacts/site_{i}/metrics.csv') for i in range(1,11)])
    all_metrics.write_csv('artifacts/all_sites_metrics.csv')
    rows=all_metrics.to_dicts()
    summary=pl.DataFrame([dict(model=name,**pooled_metrics([r for r in rows if r['model']==name]))
                         for name in sorted(set(r['model'] for r in rows))]).sort('RMSE')
    summary.write_csv('artifacts/all_sites_summary.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    ax.bar(summary['model'].to_list(),summary['RMSE'].to_list())
    ax.set_ylabel('Pooled normalized RMSE');ax.tick_params(axis='x',rotation=20)
    fig.tight_layout();fig.savefig('artifacts/all_sites_comparison.png',dpi=150);plt.close(fig)
    emit(summary.to_dicts())
@app.command('physics-experiment')
def physics_experiment(site:int=1,all_sites:bool=False,experiment_id:str|None=None):
    """独立物理融合实验；可用相同 experiment-id 续跑十站，不覆盖基线。"""
    from windpower.models.physics_experiment import run_experiment
    folder=run_experiment(range(1,11) if all_sites else [site],experiment_id)
    emit({'experiment':str(folder),'report':str(folder/'report.md')})

@app.command('evaluate-guangxi')
def evaluate_guangxi(
    farm_id: int = typer.Option(..., help='实际场站 ID'),
    target_day: str = typer.Option(..., help='北京时间业务日 YYYY-MM-DD'),
    product: str = typer.Option(..., help='day_ahead、medium（中期第 4 日）或 ultra_short'),
    issuance_id: str | None = typer.Option(None, help='日前或中期第 4 日指定的冻结发布批次 ID'),
    model_version: str | None = typer.Option(None, help='超短期指定模型版本'),
    series_id: str | None = typer.Option(None, help='超短期指定连续预测序列'),
    power_source: str = typer.Option('scada', help='参考功率的指定数据源（须经场站确认）'),
    rule_version: str = typer.Option('GX_WIND_PUBLIC_2025',
                                     help='正式公开版或单列草案版'),
    as_of: str | None = typer.Option(None, help='评价可见截止时间（带时区 ISO 8601）'),
    save: Annotated[bool, typer.Option(help='显式追加保存研究评价记录')] = False,
):
    """真实 15 分钟 MW 数据的广西政策回放；缺报或豁免口径不明时不给正式分。"""
    from datetime import date
    from windpower.evaluation.guangxi_db import score_from_database
    result = score_from_database(
        farm_id=farm_id, target_date=date.fromisoformat(target_day),
        product=product, issuance_id=issuance_id,
        model_version=model_version, series_id=series_id,
        rule_version=rule_version, power_source=power_source,
        as_of=datetime.fromisoformat(as_of) if as_of else None,
        save=save,
    )
    emit(result)

@app.command('gx-assessment-component')
def gx_assessment_component(item: str, recognized_percent: str, capacity_mw: str):
    """按正式版折算一个已认定百分数的封顶前电量，百分数输入如 58.4。"""
    from decimal import Decimal, InvalidOperation
    from windpower.evaluation.guangxi_assessment import assessment_component

    try:
        result = assessment_component(item, Decimal(recognized_percent), Decimal(capacity_mw))
    except (InvalidOperation, ValueError) as exc:
        raise typer.BadParameter(f'无效的考核项目、百分数或容量：{exc}') from exc
    emit(result)


@app.command('fit-guangxi-blend')
def fit_guangxi_blend(panel: Path, validation_start: str, validation_end: str,
                      product: str, rule_version: str = 'GX_WIND_PUBLIC_2025'):
    """在指定场站的完整验证窗选择融合权重；结束日期不含。"""
    from datetime import date
    from hashlib import sha256
    from windpower.models.guangxi_blend import select_blend

    payload = panel.read_bytes()
    result = select_blend(json.loads(payload), date.fromisoformat(validation_start),
                          date.fromisoformat(validation_end), product, rule_version)
    result['panel_sha256'] = sha256(payload).hexdigest()
    emit(result)


@contextmanager
def _data_errors():
    try:
        yield
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command('audit-nwp')
def audit_nwp(
    csv_file: Path,
    source: str = typer.Option(..., help='单个场站交付文件中的 NWP 来源'),
    start: str = typer.Option(..., help='首个北京时间目标日 YYYY-MM-DD'),
    end: str = typer.Option(..., help='截止目标日 YYYY-MM-DD，不含该日'),
    cutoff: str = typer.Option(..., help='目标日前一日的北京时间截止钟点 HH:MM'),
):
    """只读核对逐小时天气预报在日前业务截止前的可用覆盖。"""
    from datetime import date, time
    from windpower.data.nwp_delivery import audit_day_ahead

    with _data_errors():
        emit(audit_day_ahead(csv_file, source=source, start=date.fromisoformat(start),
                             end=date.fromisoformat(end), cutoff_local=time.fromisoformat(cutoff)))


@app.command('audit-f01')
def audit_f01(out_dir: F01OutputDir = F01_OUTPUT_DIR):
    """只读审计 F01 十分钟 CSV：编码、时间网格、54 列画像与规则命中。"""
    from windpower.data.scada_f01 import audit, write_quality_report
    with _data_errors():
        report = audit()
        output = write_quality_report(report, out_dir)
    emit({**{k: report[k] for k in ('file', 'identity', 'time_axis', 'label_candidate',
                                    'row_flag_hits', 'policy_eligibility')},
          'report': str(output)})

@app.command('import-f01')
def import_f01(out_dir: F01OutputDir = F01_OUTPUT_DIR):
    """审计并版本化入库 F01 SCADA；重复导入幂等，不产生重复记录。"""
    from windpower.data.scada_f01 import ingest
    with _data_errors():
        report = ingest(out_dir=out_dir)
    emit({k: report[k] for k in ('file', 'time_axis', 'row_flag_hits', 'database')})

@app.command('baseline-f01')
def baseline_f01(turbine_id: int = typer.Option(1, help='风机 ID'),
                 *, out_dir: F01OutputDir = F01_OUTPUT_DIR):
    """F01 原生 10 分钟基线：样本 -> 训练 -> 验证评价 -> 统一报告（测试集保持关闭）。"""
    from windpower.models.scada_baseline import run_baseline
    with _data_errors():
        emit(run_baseline(turbine_id=turbine_id, out_dir=out_dir))

@app.command('final-test-f01')
def final_test_f01(turbine_id: int = typer.Option(1, help='风机 ID'),
                   split: str = typer.Option('test', help='日常使用 validation；首轮 test 已评分'),
                   *, out_dir: F01OutputDir = F01_OUTPUT_DIR):
    """加载保存的模型做只读验证回放，或检查一次性评分状态。"""
    from windpower.models.scada_baseline import run_final_test
    with _data_errors():
        summary = run_final_test(turbine_id=turbine_id, out_dir=out_dir,
                                 split_name=split, write=(split == 'test'))
    if split == 'test':
        emit({m: {k: summary['models'][m][k] for k in ('MAE', 'RMSE', 'Bias', 'n')}
              for m in summary['models']})
    else:
        emit({m: dict(MAE=round(s['MAE'], 4), RMSE=round(s['RMSE'], 4))
              for m, s in summary.items()})

@app.command('run-exp')
def run_exp(
    config: Annotated[Path, typer.Argument(help='单文件实验 JSON 配置')],
    out_dir: Annotated[Path | None, typer.Option(help='输出目录，默认 runs/<experiment_id>')] = None,
    unlock_test: Annotated[bool, typer.Option(help='显式开启配置中的测试期评价')] = False,
):
    """执行十机预测实验，生成配置、指标、逐日评分和预测产物。"""
    from windpower.fleet.experiment import run_experiment

    with _data_errors():
        directory = run_experiment(config, out_dir, unlock_test=unlock_test)
    typer.echo(str(directory))


@app.command('compare-exp')
def compare_exp(
    baseline_run_dir: Path,
    candidate_run_dir: Path,
    unlock_test: Annotated[bool, typer.Option(help='对两个已解锁的实验追加测试期比较')] = False,
):
    """在共同有效点和完整日上重算两次实验的 Markdown 对比表。"""
    from windpower.fleet.experiment_comparison import compare_experiments, comparison_markdown

    with _data_errors():
        comparison = compare_experiments(baseline_run_dir, candidate_run_dir, unlock_test=unlock_test)
    typer.echo(comparison_markdown(comparison))


@app.command('calibrate-ultra-residual')
def calibrate_ultra_residual_cmd(config: Path, receipt: Path, half_life_hours: float = 36.):
    """用训练期前向折拟合超短期在线残差观测器的阻尼系数。"""
    from windpower.fleet.experiment import calibrate_ultra_residual

    with _data_errors():
        result = calibrate_ultra_residual(config, receipt, half_life_hours=half_life_hours)
    typer.echo(str(result))

@app.command('sync-nwp')
def sync_nwp(
    dry_run: Annotated[bool, typer.Option('--dry-run', help='仅打印拉取计划，不写盘也不联网')] = False,
    health_check: Annotated[bool, typer.Option('--health', help='检查当日目标日 D+1 的 P0 必选源是否齐备合规')] = False,
    group: str | None = typer.Option(None, '--group', help='按源组选择：p0/p1/p2/extended/all/experimental'),
    sources: str | None = typer.Option(None, '--sources', help='源列表，如 aifs18 或逗号分隔；默认全部已稳定接入源'),
    start: str | None = typer.Option(None, '--start', help='回补起始目标日 YYYY-MM-DD'),
    stop_exclusive: str | None = typer.Option(None, '--stop-exclusive', help='回补结束目标日 YYYY-MM-DD，不含'),
    workers: int = typer.Option(3, '--workers', help='并发下载线程数 1–12'),
    db: Annotated[bool, typer.Option('--db', help='将新拉取合规瓦片幂等登记到本机 TimescaleDB 底层表')] = False,
    today: str | None = typer.Option(None, '--today', help='回放/测试用北京时间今日 YYYY-MM-DD，默认当前 CST 日期'),
):
    """每日增量采集或历史回补广西日前 P0 核心与 P1/P2 前瞻 NWP，并维护本地状态账本。"""
    from datetime import date
    from windpower.fleet import nwp_sync

    try:
        today_date = date.fromisoformat(today) if today else nwp_sync.today_cst()
        if health_check:
            if dry_run or start or stop_exclusive or db:
                raise typer.BadParameter('--health 不能与 --dry-run/--start/--stop-exclusive/--db 同用')
            report = nwp_sync.health_report(today_date)
            emit(report)
            raise typer.Exit(code=0 if report['p0_healthy'] else 1)
        if (start is None) != (stop_exclusive is None):
            raise typer.BadParameter('--start 与 --stop-exclusive 必须同时提供')
        if start is not None:
            first = date.fromisoformat(start)
            stop = date.fromisoformat(stop_exclusive)
            if not first < stop:
                raise typer.BadParameter('--start 必须早于 --stop-exclusive')
            targets = [date.fromordinal(first.toordinal() + i)
                       for i in range((stop - first).days)]
            mode, primary = 'backfill', None
        else:
            targets = nwp_sync.default_targets(today_date)
            mode, primary = 'incremental', today_date + nwp_sync.DAY
        if group is not None and sources is not None:
            raise typer.BadParameter('--group 与 --sources 不能同时提供')
        if group is not None:
            selected = nwp_sync.parse_group(group)
        else:
            selected = nwp_sync.parse_sources(sources)
        if not 1 <= workers <= 12:
            raise typer.BadParameter('--workers 必须在 1–12 之间')
        summary = nwp_sync.sync_window(
            targets, selected, workers=workers, mode=mode, today=today_date,
            primary_target=primary, dry_run=dry_run, write_db=db,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    emit(summary)
    if not dry_run:
        p0_selected = [name for name in selected
                       if nwp_sync.SOURCE_REGISTRY[name].group == 'p0']
        if p0_selected:
            failed = any(slot['status'] == 'error' and slot['source'] in p0_selected
                         for slot in summary['slots'])
        else:
            failed = bool(summary['counts']['error'])
        if failed:
            raise typer.Exit(code=1)


if __name__=='__main__':app()
