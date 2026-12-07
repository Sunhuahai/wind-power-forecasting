"""F01 规范行读取及按配置文件调用的样本接口。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import polars as pl
from sqlalchemy import select

from windpower.db.core import engine
from windpower.db.turbine_schema import turbine_scada_10m
from windpower.features import scada_matrix
from windpower.features.scada_matrix import (
    BASELINE_COLUMNS, FEATURE_COLUMNS, POWER_LAGS, STEP, WIND_LAGS,
)

DEFAULT_CONFIG = 'configs/f01_experiment.json'


def load_turbine_frame(turbine_id: int = 1, *, file_id: str | None = None,
                       observed_before: datetime | None = None) -> pl.DataFrame:
    """读取指定风机的规范行，可限定文件版本及观测时间上界（不含）。"""
    columns = turbine_scada_10m.c
    query = select(
        columns.observed_at, columns.grid_active_power_kw, columns.nacelle_wind_speed_ms,
        columns.ambient_temp_c, columns.rotor_rpm, columns.generator_rpm,
        columns.pitch1_deg, columns.pitch2_deg, columns.pitch3_deg, columns.generating_h,
        columns.fault_h, columns.maintenance_h, columns.normal_h, columns.env_abnormal_h,
        columns.env_normal_h, columns.file_id,
    ).where(columns.turbine_id == turbine_id)
    if file_id is not None:
        query = query.where(columns.file_id == file_id)
    if observed_before is not None:
        query = query.where(columns.observed_at < observed_before)
    with engine().connect() as conn:
        rows = conn.execute(query.order_by(columns.observed_at)).mappings().all()
    if not rows:
        raise ValueError('No matching turbine_scada_10m rows; run import-f01 for the registered file')
    return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)


def build_samples(frame: pl.DataFrame, config_path: str | Path = DEFAULT_CONFIG,
                  turbine_id: int = 1) -> tuple[pl.DataFrame, dict]:
    return scada_matrix.build_samples(frame, json.loads(Path(config_path).read_text()), turbine_id)


def split_by_target(frame: pl.DataFrame, name: str,
                    config_path: str | Path = DEFAULT_CONFIG) -> pl.DataFrame:
    return scada_matrix.split_by_target(frame, name, json.loads(Path(config_path).read_text()))
