"""Configuration contract shared by fleet experiment commands."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, time
from functools import cache
from pathlib import Path

from jsonschema import Draft202012Validator

from windpower.data.scada_grid import STEP_MINUTES
from windpower.fleet.curtailment import TURBINE_NOMINAL_KW
from windpower.fleet.data import D1_CUTOFF, GFS_D1_EXTRA_FIELDS, GFS_VARIABLES, GFS_WIND_VARIABLES
from windpower.fleet.features import D1_CURVE_GROUPS
from windpower.fleet.temporal_weighting import validate_temporal_weighting

LOCAL_WIND_OOF_BLOCK_DAYS = 30
LOCAL_WIND_OOF_FOLDS = 4


@dataclass(frozen=True)
class DateWindows:
    train_start: date
    train_end_exclusive: date
    validation_start: date
    validation_end_exclusive: date
    test_start: date
    test_end_exclusive: date
    gap_days: int

    def splits(self, unlock_test: bool) -> dict[str, tuple[date, date]]:
        periods = {"validation": (self.validation_start, self.validation_end_exclusive)}
        if unlock_test:
            periods["test"] = (self.test_start, self.test_end_exclusive)
        return periods


@dataclass(frozen=True)
class ExperimentConfig:
    document: dict
    text: str
    sha256: str
    windows: DateWindows


@cache
def _schema_validator() -> Draft202012Validator:
    path = Path(__file__).with_name("experiment.schema.json")
    if not path.is_file():
        path = Path(__file__).resolve().parents[3] / "configs/experiments/experiment.schema.json"
    return Draft202012Validator(json.loads(path.read_text(encoding="utf-8")),
                                format_checker=Draft202012Validator.FORMAT_CHECKER)


def parse_experiment_config(raw: bytes) -> ExperimentConfig:
    text = raw.decode("utf-8")
    document = json.loads(text)
    json.dumps(document, allow_nan=False)
    error = next(_schema_validator().iter_errors(document), None)
    if error is not None:
        path = ".".join(map(str, error.absolute_path)) or "config"
        raise ValueError(f"{path}: {error.message}")
    windows = DateWindows(**{
        key: date.fromisoformat(value) if key != "gap_days" else value
        for key, value in document["data"]["windows"].items()
    })
    if not (windows.train_start < windows.train_end_exclusive <= windows.validation_start
            < windows.validation_end_exclusive <= windows.test_start < windows.test_end_exclusive):
        raise ValueError("Expected chronological, non-overlapping train, validation and test dates")
    if (windows.validation_start - windows.train_end_exclusive).days < windows.gap_days:
        raise ValueError("The registered training gap must precede the validation window")
    debias_mode = document["data"].get("causal_debias_mode", "window_mean")
    if debias_mode not in ("window_mean", "dab"):
        raise ValueError("causal_debias_mode must be 'window_mean' or 'dab'")
    if debias_mode == "dab" and not any(document["data"].get(f"{source}_causal_debias", False)
                                        for source in ("ifs_oper_12z", "aifs_single_12z", "aifs_single_18z")):
        raise ValueError("causal_debias_mode='dab' requires an enabled causal 12Z debias source")

    task = document["task"]
    if sources := document.get("product", {}).get("equal_weight_sources"):
        if (task != "ultra_short" or document["model"]["type"] != "rolling_joint_gx"
                or "online_residual_ema" in document["product"] or document["experiment_id"] in sources):
            raise ValueError("Equal-weight blending requires separate ultra-short source runs")
    if document["model"]["type"] == "rolling_tree" and task != "ultra_short":
        raise ValueError("Rolling trees require ultra-short forecasts")
    if ema := document.get("product", {}).get("online_residual_ema"):
        if (task != "ultra_short" or document["model"]["type"] != "rolling_joint_gx"
                or ema["source_run"] == document["experiment_id"]):
            raise ValueError("Online residual EMA needs a different frozen joint rolling run")
    ensemble = document["model"].get("ensemble", {})
    weights_by_lead = ensemble.get("frozen_weights_by_lead", {})
    if weights_by_lead and task != "medium_term":
        raise ValueError("Lead-specific frozen weights require medium term")
    frozen_vectors = list(weights_by_lead.values())
    if "frozen_weights" in ensemble:
        frozen_vectors.append(ensemble["frozen_weights"])
    for weights in frozen_vectors:
        if len(weights) != 1 + len(ensemble["members"]) or not math.isclose(sum(weights), 1.):
            raise ValueError("Frozen weights must sum to one and match the ensemble members")
    if (fixed := ensemble.get("fixed_weights")) is not None:
        if (not isinstance(fixed, list) or len(fixed) != 1 + len(ensemble["members"])
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) or value < 0. for value in fixed)
                or not math.isclose(sum(fixed), 1.)):
            raise ValueError("Fixed weights must be non-negative, sum to one and match the ensemble members")
    gfs = document["data"].get("gfs", {})
    if gfs.get("rolling_spatial", False) and (task != "ultra_short" or gfs["source"] != "postgres_gfs_rolling"):
        raise ValueError("Rolling GFS 3×3 is only supported for ultra-short rolling weather")
    features = document["features"]
    if features["groups"].get("boundary_layer_shear_gust", False) and (
        task != "day_ahead" or gfs.get("cycle_utc") != 18 or not gfs["allow_missing"]
        or features["missing_policy"] != "allow_feature_nan" or features["groups"].get("daily_weather_context", False)
        or not set((*GFS_WIND_VARIABLES, *GFS_D1_EXTRA_FIELDS)) <= set(gfs["variables"])
    ):
        raise ValueError("Boundary-layer shear/gust requires D+1 GFS 18Z core and supplemental fields with missing-value support")
    if "ifs_ens_rolling_snapshot" in document["data"] and (
        task != "ultra_short" or document["model"]["type"] not in {"rolling_joint_gx", "rolling_tree"}
        or not document["model"]["params"].get("nacelle_gfs_assimilation", False)
    ):
        raise ValueError("Rolling IFS ENS requires joint or tree ultra-short inputs with nacelle/GFS assimilation")
    if document["data"].get("ifs_ens_rolling_spatial", False) and "ifs_ens_rolling_snapshot" not in document["data"]:
        raise ValueError("Rolling IFS 3×3 requires a pinned rolling IFS snapshot")
    context_keys = ("spatial_context_leads", "laf_context_leads", "density_context_leads")
    for leads in (gfs[key] for key in context_keys if key in gfs):
        estimators = (document["model"], *ensemble.get("members", ()))
        if (task == "ultra_short" or (task == "day_ahead" and leads != [1])
                or document["data"]["gfs"]["cycle_utc"] != 18
                or not any(model["type"] in {"day_transformer", "day_tide"} for model in estimators)):
            raise ValueError("Extra context requires a day transformer, 18Z, and a registered business lead")
    operational = {"ifs_oper_12z_snapshot", "aifs_single_12z_snapshot",
                   "aifs_single_18z_snapshot"} & document["data"].keys()
    if operational and (task != "day_ahead" or "ifs_ens" not in document["data"]):
        raise ValueError("Operational 12Z wind requires a D+1 IFS ENS baseline")
    if document["data"].get("ifs_oper_12z_bounded_delta", False) and (
        task != "day_ahead" or "ifs_oper_12z_snapshot" not in document["data"] or "ifs_ens" not in document["data"]
    ):
        raise ValueError("Bounded operational 12Z delta requires D+1 IFS ENS and a pinned ifs_oper_12z_snapshot")
    if document["data"].get("aifs_single_12z_causal_debias", False) and (
        task != "day_ahead" or "aifs_single_12z_snapshot" not in document["data"] or "ifs_ens" not in document["data"]
    ):
        raise ValueError("Causal AIFS 12Z debias requires D+1 IFS ENS and a pinned aifs_single_12z_snapshot")
    if document["data"].get("aifs_single_18z_causal_debias", False) and (
        task != "day_ahead" or "aifs_single_18z_snapshot" not in document["data"] or "ifs_ens" not in document["data"]
    ):
        raise ValueError("Causal AIFS 18Z debias requires D+1 IFS ENS and a pinned aifs_single_18z_snapshot")
    if "aifs_single_12z_causal_debias_mode" in document["data"] and (
        not document["data"].get("aifs_single_12z_causal_debias", False)
    ):
        raise ValueError("Causal AIFS 12Z debias mode requires aifs_single_12z_causal_debias")
    if document["data"].get("aifs_single_12z_causal_debias_mode", "scalar") not in ("scalar", "affine"):
        raise ValueError("Causal AIFS 12Z debias mode must be 'scalar' or 'affine'")
    if document["data"].get("ifs_oper_12z_causal_debias", False) and (
        task != "day_ahead" or "ifs_oper_12z_snapshot" not in document["data"] or "ifs_ens" not in document["data"]
    ):
        raise ValueError("Causal IFS 12Z debias requires D+1 IFS ENS and a pinned ifs_oper_12z_snapshot")
    if document["data"].get("oper_12z_scalar_speed_interp", False) and (
        task != "day_ahead" or not operational or "ifs_ens" not in document["data"]
    ):
        raise ValueError("Scalar operational 12Z speed interpolation requires D+1 IFS ENS and pinned 12Z")
    if document["data"].get("ifs_oper_12z_spatial_mean", False) and (
        task != "day_ahead" or "ifs_oper_12z_snapshot" not in document["data"] or "ifs_ens" not in document["data"]
    ):
        raise ValueError("IFS 12Z 3x3 spatial mean speed requires D+1 IFS ENS and a pinned ifs_oper_12z_snapshot")
    if "min_member_weight" in ensemble:
        weight = ensemble["min_member_weight"]
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or not 0.0 <= weight <= 0.5):
            raise ValueError("Ensemble min_member_weight must be within [0.0, 0.5]")
    if online := ensemble.get("online_aggregation"):
        from windpower.fleet.online_ensemble import resolve_online_parameters

        if task not in ("day_ahead", "medium_term"):
            raise ValueError("Online ensemble aggregation is registered only for D+1 and medium-term ensembles")
        if online.get("mode") not in ("online_boa", "online_hedge"):
            raise ValueError("Online ensemble mode must be 'online_boa' or 'online_hedge'")
        if "block_days" in ensemble or "folds" in ensemble:
            raise ValueError("Online ensemble aggregation cannot be combined with static OOF folds")
        if ("frozen_weights" in ensemble or "frozen_weights_by_lead" in ensemble
                or ensemble.get("fixed_weights") is not None):
            raise ValueError("Online ensemble aggregation cannot be combined with frozen weights")
        resolve_online_parameters(online)
    for estimator in (document["model"], *document["model"].get("ensemble", {}).get("members", ())):
        if estimator.get("drop_operational_12z", False) and (
            task != "day_ahead" or not operational or "ifs_ens" not in document["data"]
        ):
            raise ValueError("Dropping operational 12Z requires D+1 IFS ENS and pinned operational 12Z")
        if "drop_operational_12z_sources" in estimator:
            sources = estimator["drop_operational_12z_sources"]
            if estimator.get("drop_operational_12z", False):
                raise ValueError("drop_operational_12z and drop_operational_12z_sources are mutually exclusive")
            if task != "day_ahead" or not operational or "ifs_ens" not in document["data"]:
                raise ValueError("Dropping operational 12Z sources requires D+1 IFS ENS and pinned operational 12Z")
            missing_sources = [source for source in sources
                               if f"{source}_snapshot" not in document["data"]]
            if not sources or missing_sources:
                raise ValueError(f"Dropping operational 12Z sources requires pinned snapshots: {missing_sources}")
        if bypass := estimator.get("pointwise_bypass_12z", False):
            if estimator["type"] != "day_transformer":
                raise ValueError("Pointwise bypass 12Z is registered only for Day Transformer")
            if (estimator.get("drop_operational_12z", False)
                    or "drop_operational_12z_sources" in estimator):
                raise ValueError("pointwise_bypass_12z and drop_operational_12z are mutually exclusive")
            if task != "day_ahead" or not operational or "ifs_ens" not in document["data"]:
                raise ValueError("Pointwise bypass 12Z requires D+1 IFS ENS and pinned operational 12Z")
            if isinstance(bypass, list):
                missing_sources = [source for source in bypass
                                   if f"{source}_snapshot" not in document["data"]]
                if not bypass or missing_sources:
                    raise ValueError(
                        f"Pointwise bypass 12Z requires pinned snapshots: {missing_sources}")
    if ifs := document["data"].get("ifs_ens"):
        if ifs.get("local_wind_correction", False) and task not in ("day_ahead", "medium_term"):
            raise ValueError("Local IFS wind correction requires D+1 or medium D+4 forecasts")
        aifs_blend_ready = any(
            document["data"].get(f"{source}_snapshot")
            and document["data"].get(f"{source}_causal_debias", False)
            for source in ("aifs_single_12z", "aifs_single_18z")
        )
        aifs_blend = ifs.get("local_wind_aifs_blend", False)
        if not (isinstance(aifs_blend, bool) or aifs_blend in ("laf", "laf_wale")):
            raise ValueError("Local wind AIFS blending must be a boolean, 'laf' or 'laf_wale'")
        if aifs_blend and (
            task != "day_ahead" or not ifs.get("local_wind_correction", False) or not aifs_blend_ready
        ):
            raise ValueError(
                "Local wind AIFS blending requires D+1 local wind correction, debiased AIFS and its snapshot")
        if aifs_blend in ("laf", "laf_wale") and not all(
            document["data"].get(f"{source}_snapshot")
            and document["data"].get(f"{source}_causal_debias", False)
            for source in ("aifs_single_12z", "aifs_single_18z")
        ):
            raise ValueError("Local wind AIFS LAF blending requires both debiased AIFS 12Z and 18Z snapshots")
        if ifs.get("local_wind_kernel", "hard") != "hard" and not ifs.get("local_wind_correction", False):
            raise ValueError("Local wind kernel requires local wind correction")
        if "site_wind_model" in ifs:
            site = ifs["site_wind_model"]
            common_bad = (not ifs.get("local_wind_correction") or not ifs.get("spatial_context")
                          or ifs.get("cross_source_physics") or windows.gap_days < 1)
            if task == "day_ahead":
                bad = (common_bad or document["retrain_mode"] != "expanding"
                       or "gefs_ens" in document["data"])
                if bad:
                    raise ValueError("Site wind model requires expanding D+1 IFS spatial and analogue inputs only")
            elif task == "medium_term":
                bad = (common_bad or site.get("type") == "graph"
                       or document["retrain_mode"] not in ("static", "expanding")
                       or ("retrain_schedule" not in document and "step_days" not in site))
                if bad:
                    raise ValueError(
                        "Site wind model for medium D+4 requires IFS spatial/analogue inputs, no graph or "
                        "cross-source physics, and a registered retrain step")
            else:
                raise ValueError("Site wind model requires D+1 or medium D+4 IFS spatial and analogue inputs")
        if (ifs.get("site_wind_model", {}).get("params", {}).get("per_turbine_deviation")
                or ifs.get("site_wind_model", {}).get("params", {}).get("deviation_only")) \
                and ifs.get("site_wind_model", {}).get("type") not in ("lightgbm", "flow"):
            raise ValueError("Per-turbine wind deviations require the LightGBM or flow site wind model")
        if ifs.get("site_wind_model", {}).get("params", {}).get("flow_channels") \
                and ifs.get("site_wind_model", {}).get("type") != "lightgbm":
            raise ValueError("Flow quantile channels require the LightGBM site wind model")
        site_params = ifs.get("site_wind_model", {}).get("params", {})
        if site_params.get("sector_terrain_speedup", False) and not (
                site_params.get("per_turbine_deviation", False) or site_params.get("deviation_only", False)):
            raise ValueError("Sector terrain speedup requires per-turbine wind deviations")
        oof_ensemble = ("block_days" in ensemble and "folds" in ensemble
                        and "frozen_weights" not in ensemble and "frozen_weights_by_lead" not in ensemble
                        and ensemble.get("fixed_weights") is None)
        frozen_ensemble = ("frozen_weights" in ensemble
                           or (task == "medium_term" and "frozen_weights_by_lead" in ensemble)
                           or ensemble.get("fixed_weights") is not None
                           or oof_ensemble
                           or "online_aggregation" in ensemble)
        if "local_wind_blend" in ifs and (
            not ifs.get("local_wind_correction")
            or not (frozen_ensemble or (document["model"]["type"] == "day_tide" and "ensemble" not in document["model"]))
            or any("fleet_head" in member for member in (document["model"], *ensemble.get("members", ())))
        ):
            raise ValueError("Local wind blending requires local correction and training-fixed turbine ensembles")
        if ifs.get("local_wind_blend") == "oof":
            training_days = (windows.train_end_exclusive - windows.train_start).days
            if training_days <= LOCAL_WIND_OOF_FOLDS * LOCAL_WIND_OOF_BLOCK_DAYS + windows.gap_days + 3:
                raise ValueError("OOF local wind blending requires enough training days for chronological folds")
        if ifs.get("reference_drop_operational", False) and (
            "local_wind_blend" not in ifs
            or not ({"ifs_oper_12z_snapshot", "aifs_single_12z_snapshot",
                     "aifs_single_18z_snapshot"} & document["data"].keys())
        ):
            raise ValueError("Dropping operational 12Z from the reference requires local wind blending and 12Z")
        expected_lead = {"day_ahead": [1], "medium_term": [4]}.get(task)
        single_tide = document["model"]["type"] == "day_tide" and "ensemble" not in document["model"]
        fusion_ready = single_tide or (
            document["model"]["type"] == "lightgbm"
            and any(member["type"] in {"day_transformer", "day_tide"}
                    for member in ensemble.get("members", ()))
        )
        if (ifs["context_leads"] != expected_lead or not fusion_ready
                or document["features"]["missing_policy"] != "allow_feature_nan"):
            raise ValueError("IFS ENS requires missing-aware LightGBM/Transformer fusion for D+1 or medium D+4")
        if ifs.get("cross_source_physics", False) and (gfs.get("cycle_utc") != 18
                or ("gefs_ens" in document["data"]) != (task == "medium_term")):
            raise ValueError("Cross-source physics requires GFS 18Z and GEFS only for medium D+4")
    if gefs := document["data"].get("gefs_ens"):
        if ifs is None or gefs["context_leads"] != ifs["context_leads"]:
            raise ValueError("GEFS ENS requires IFS ENS on the same D+1 or D+4 context")
    if task == "ultra_short":
        _validate_ultra_config(document, windows)
    else:
        expected = "postgres_gfs_d1" if task == "day_ahead" else "postgres_gfs_7d"
        if document["data"].get("gfs", {}).get("source") != expected:
            raise ValueError(f"{task} requires {expected}")
        if document["data"]["gfs"].get("dual_cycle") and document["data"]["gfs"]["cycle_utc"] != 18:
            raise ValueError("Dual context uses 18Z as the primary cycle and 12Z as the earlier run")
        _validate_d1_config(document, windows)
        if task == "medium_term" and (document["evaluation"]["compare_15m"] or document["evaluation"].get("replay_from")
                                     or document["model"].get("fleet_head") == "reconcile"
                                     or document["model"].get("early_stopping")):
            raise ValueError("Medium term requires native scoring and lead-safe forecasting")
    return ExperimentConfig(document, text, hashlib.sha256(raw).hexdigest(), windows)


def _validate_ultra_config(document: dict, windows: DateWindows) -> None:
    model = document["model"]
    settings = document.get("product", {})
    if model.get("weight_scope", "turbine") != "turbine":
        raise ValueError("Fleet weight scope is registered only for day-ahead and medium-term tree models")
    if temporal := model.get("temporal_sample_weighting"):
        if model["type"] != "rolling_joint_gx":
            raise ValueError("Ultra-short temporal sample weighting requires rolling_joint_gx")
        validate_temporal_weighting(temporal)
    if model.get("monotone_wind_speed_constraints", False):
        raise ValueError("Monotone constraints are registered for day-ahead/medium models")
    if windows.gap_days < 1 or not settings or settings["lags"][0] != 1:
        raise ValueError("Ultra-short forecasts need a full day of training gap and a last-completed-slot input")
    if document["evaluation"]["compare_15m"] or document["evaluation"].get("replay_from"):
        raise ValueError("Ultra-short experiments use the native ten-minute research grid")
    joint = model["type"] == "rolling_joint_gx"
    if model["type"] == "rolling_tree" and "frozen_alpha" not in settings.get("lead_blend", {}):
        raise ValueError("Rolling trees require a frozen persistence blend")
    if joint or model["type"] == "rolling_tree":
        if (not document["data"].get("gfs") or "lead_blend" not in settings or model.get("ensemble")
                or "persistence_through_minutes" in settings
                or model["weight_mode"] != "guangxi_inverse_denominator_squared"):
            raise ValueError("Joint rolling GX requires as-of GFS and one registered lead blend")
        if settings["lead_blend"].get("uncertainty_alpha_gate", False) and (
                model["type"] != "rolling_joint_gx" or "frozen_alpha" not in settings["lead_blend"]
                or "ifs_ens_rolling_snapshot" not in document["data"]):
            raise ValueError(
                "Uncertainty alpha gate requires joint rolling frozen_alpha and pinned rolling IFS snapshot")
        if (model["params"].get("curtailment_gating_enabled", False)
                and not set(document["data"]["turbines"]) <= TURBINE_NOMINAL_KW.keys()):
            raise ValueError("Curtailment gating requires registered turbine model capacities")
        if model["params"].get("fleet_attention", False) and model["params"]["hidden_size"] % 4:
            raise ValueError("Joint fleet attention requires hidden_size divisible by four")
        if model["params"].get("trend_channels", False) and not {1, 3, 6} <= set(settings["lags"]):
            raise ValueError("Trend channels require lags 1, 3 and 6")
        if model["params"].get("scada_ramp_trend_features", False) and (
                model["type"] != "rolling_joint_gx" or max(settings["lags"]) < 7):
            raise ValueError("SCADA ramp trend features require joint rolling lags covering seven steps")
        if model["params"].get("ifs_quantiles", False) and "ifs_ens_rolling_snapshot" not in document["data"]:
            raise ValueError("IFS quantiles require a pinned rolling IFS snapshot")
        if model["params"].get("gefs_rolling", False) and "gefs_ens_rolling_snapshot" not in document["data"]:
            raise ValueError("GEFS rolling requires a pinned gefs_ens_rolling_snapshot")
        params = model["params"]
        if params.get("advection_graph_attn", False) and (
            "ifs_ens_rolling_snapshot" not in document["data"] or params.get("fleet_attention", False)
            or params["hidden_size"] % 4 or "frozen_alpha" not in settings["lead_blend"]
        ):
            raise ValueError("Advection graph needs rolling IFS, four attention heads, and a frozen lead blend")
        wind_aux = params.get("wind_aux_weight", 0.)
        if wind_aux and not params.get("nacelle_gfs_assimilation", False):
            raise ValueError("Wind and availability training requires registered nacelle SCADA assimilation")
        if params.get("physics_power_synthesis", False) and not (wind_aux and params.get("bounded_residual_head", False)):
            raise ValueError("Physics power synthesis requires the wind auxiliary and bounded residual heads")
    elif (model["type"] not in {"persistence", "lightgbm"} or model["scope"] != "per_turbine"
          or "lead_blend" in settings):
        raise ValueError("Standard ultra-short experiments require per-turbine persistence or LightGBM")
    if gfs := document["data"].get("gfs"):
        if (model["type"] not in {"lightgbm", "rolling_joint_gx", "rolling_tree"} or gfs["source"] != "postgres_gfs_rolling"
                or set(gfs["variables"]) != set(GFS_WIND_VARIABLES) or gfs.get("dual_cycle")
                or not gfs["allow_missing"]):
            raise ValueError("Rolling GFS requires the issued 100 m speed/direction archive and missing-weather support")
    if model.get("training_cleaning") or model.get("fleet_head"):
        raise ValueError("Ultra-short models use causal SCADA history and native turbine forecasts")
    if early := model.get("early_stopping"):
        if not joint:
            raise ValueError("Ultra-short early stopping requires the joint rolling GX model")
        training_days = (windows.train_end_exclusive - windows.train_start).days
        blend = settings["lead_blend"]
        if "block_days" in blend:
            training_days -= blend["block_days"] * blend["folds"] + windows.gap_days
        if training_days <= early["inner_validation_days"] + windows.gap_days:
            raise ValueError("Joint rolling early stopping needs a fit period before the gapped inner fold")
    if ensemble := model.get("ensemble"):
        if (model["type"] != "lightgbm" or len(ensemble["members"]) != 1
                or ensemble["members"][0]["type"] not in {"day_torch", "rolling_transformer"}):
            raise ValueError("Ultra-short ensembles require LightGBM and one rolling sequence member")
        member = ensemble["members"][0]
        if member["type"] == "rolling_transformer" and member["params"]["d_model"] % member["params"]["nhead"]:
            raise ValueError("Rolling Transformer requires divisible attention heads")


def _validate_d1_config(document: dict, windows: DateWindows) -> None:
    if windows.gap_days < 1:
        raise ValueError("D+1 training needs a full-day gap before the first validation target")
    features = document["features"]
    groups = features["groups"]
    variables = set(document["data"]["gfs"]["variables"])
    if variables.difference(GFS_VARIABLES):
        raise ValueError("Requested GFS fields are unavailable from the registered D+1 archive")
    if not (any(groups[name] for name in D1_CURVE_GROUPS)
            or groups.get("extra_weather") or groups.get("history_window") or groups.get("daily_weather_context")):
        raise ValueError("At least one feature group is required")
    required = set(groups.get("extra_weather", ()))
    if groups["wind_speed"] or groups["wind_direction_components"]:
        required.add(GFS_WIND_VARIABLES[0])
    if groups["wind_direction_components"]:
        required.add(GFS_WIND_VARIABLES[1])
    if groups.get("daily_weather_context"):
        required.update((*GFS_WIND_VARIABLES, *GFS_D1_EXTRA_FIELDS))
    if groups.get("scada_lowdim_state"):
        required.add(GFS_WIND_VARIABLES[0])
    if not required <= variables:
        raise ValueError(f"Missing configured GFS fields: {sorted(required - variables)}")
    if history := groups.get("history_window"):
        last_at = time.fromisoformat(history["last_at"])
        if last_at.minute % STEP_MINUTES or last_at > D1_CUTOFF:
            raise ValueError("SCADA history must end on the ten-minute grid by D-1 08:45")
    if groups.get("gfs_upwind_lag_features", False) and (
            document["task"] != "day_ahead" or document["data"]["gfs"].get("cycle_utc") != 18):
        raise ValueError("GFS upwind lag features require D+1 18Z GFS")

    model = document["model"]
    model_type = model["type"]
    transformer = model_type == "day_transformer"
    tide = model_type == "day_tide"
    if transformer or tide:
        params = model["params"]
        label = "Day Transformer" if transformer else "Day Tide"
        levels = params.get("quantiles", ())
        if any(right <= left for left, right in zip(levels, levels[1:])):
            raise ValueError(f"{label} quantiles must be strictly increasing")
        if transformer and "memory_hours" in params and (
                type(params["memory_hours"]) is not int or not 48 <= params["memory_hours"] <= 72):
            raise ValueError("Transformer memory needs 48–72 whole hours before the SCADA cutoff")
        if (document["data"]["gfs"]["cycle_utc"] != 18
                or features["missing_policy"] != "allow_feature_nan"
                or not all(groups[name] for name in ("wind_speed", "power_lag_48h", "time_of_day"))
                or model["weight_mode"] != "guangxi_inverse_denominator_squared"):
            raise ValueError(f"{label} requires 18Z, wind and history groups, missing-feature masks and GX loss")
        if transformer and params.get("turbine_wind_film", False):
            ifs = document["data"].get("ifs_ens", {})
            site_params = ifs.get("site_wind_model", {}).get("params", {})
            if not (ifs.get("local_wind_correction", False)
                    and (site_params.get("per_turbine_deviation", False)
                         or site_params.get("deviation_only", False))):
                raise ValueError("Turbine wind FiLM requires per-turbine local IFS wind correction")
        if transformer and params.get("multi_scale_conv", False) and params["num_layers"] < 2:
            raise ValueError("Multi-scale convolution requires at least two Transformer layers")
        if params.get("exogenous_cross_attention", False) and not transformer:
            raise ValueError("Exogenous cross attention is registered only for Day Transformer")
        if transformer and (params["d_model"] % params["nhead"]
                            or model.get("fleet_head") or model.get("prediction_bounds_kw") or model.get("ensemble")):
            raise ValueError("Day Transformer requires divisible attention heads and a single capacity-bounded fleet output")
        if tide and (model["scope"] != "joint_fleet" or model.get("fleet_head")
                     or model.get("prediction_bounds_kw") or model.get("ensemble")):
            raise ValueError("Day Tide requires joint_fleet scope and a single capacity-bounded fleet output")
    elif model["scope"] == "joint_fleet":
        raise ValueError("Joint fleet fitting is registered for Day Transformer and Day Tide")
    if model_type in {"persistence", "rolling_transformer"}:
        raise ValueError(f"{model_type} is registered only for ultra_short")
    if model.get("weather_regime_features", False):
        ifs = document["data"].get("ifs_ens", {})
        if (document["task"] != "medium_term" or model_type != "lightgbm"
                or model["scope"] != "per_turbine"
                or not ifs.get("spatial_context", False)
                or 4 not in ifs.get("context_leads", ())):
            raise ValueError(
                "Weather regime features require medium-term per-turbine LightGBM and D+4 IFS spatial context")
        if GFS_WIND_VARIABLES[0] not in variables:
            raise ValueError("Weather regime features require the issued GFS wind speed variable")
    if model.get("cycle_evolution") and (model_type != "lightgbm" or not document["data"]["gfs"].get("dual_cycle")):
        raise ValueError("Tree cycle evolution requires LightGBM and dual 12Z/18Z context")
    tree_types = {"lightgbm", "catboost", "hist_gradient_boosting"}
    sequence_types = {"day_torch", "day_ridge"}
    if model.get("monotone_wind_speed_constraints", False) and model_type != "lightgbm":
        raise ValueError("Monotone wind speed constraints require a LightGBM model")
    if (threshold := model.get("hurdle_active_threshold_ratio")) is not None:
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold) or not 0. < float(threshold) < 1.):
            raise ValueError("hurdle_active_threshold_ratio must be null or within (0, 1)")
        if model_type != "lightgbm" or model["scope"] != "per_turbine" or model.get("fleet_head"):
            raise ValueError("Hurdle GX two-stage fitting requires per-turbine LightGBM without a fleet head")
    if (downweight := model.get("scada_status_downweight")) is not None:
        if (isinstance(downweight, bool) or not isinstance(downweight, (int, float))
                or not math.isfinite(downweight) or not 0. < float(downweight) <= 1.):
            raise ValueError("scada_status_downweight must be null or within (0, 1]")
        if (model_type not in tree_types | {"day_transformer", "day_tide"}
                or model.get("fleet_head") or model.get("weight_mode") != "guangxi_inverse_denominator_squared"):
            raise ValueError("SCADA status downweight requires a weighted tree or Transformer estimator without a fleet head")
        if model_type in tree_types and model["scope"] != "per_turbine":
            raise ValueError("SCADA status downweight for trees requires per-turbine fitting")
    if temporal := model.get("temporal_sample_weighting"):
        validate_temporal_weighting(temporal)
        if model_type not in tree_types | sequence_types | {"day_transformer", "day_tide"}:
            raise ValueError("Temporal sample weighting requires a LightGBM, tree, sequence or Transformer model")
        if model_type in tree_types | sequence_types and model["scope"] != "per_turbine":
            raise ValueError("Temporal sample weighting requires per-turbine tree/sequence fitting")
    weight_power = model.get("weight_power", 2.0)
    weight_floor_ratio = model.get("weight_floor_ratio", 0.2)
    if (isinstance(weight_power, bool) or not isinstance(weight_power, (int, float))
            or not math.isfinite(weight_power) or float(weight_power) <= 0.):
        raise ValueError("weight_power must be a finite positive number")
    if (isinstance(weight_floor_ratio, bool) or not isinstance(weight_floor_ratio, (int, float))
            or not math.isfinite(weight_floor_ratio) or not 0. < float(weight_floor_ratio) <= 1.):
        raise ValueError("weight_floor_ratio must be within (0, 1]")
    if not (math.isclose(float(weight_power), 2.0) and math.isclose(float(weight_floor_ratio), 0.2)):
        if (model_type != "lightgbm" or model["scope"] != "per_turbine"
                or model.get("weight_mode") != "guangxi_inverse_denominator_squared"
                or model.get("weight_search") or model.get("weight_scope", "turbine") != "turbine"
                or model.get("fleet_head")):
            raise ValueError(
                "LightGBM weight_power/weight_floor_ratio require per-turbine weighted LightGBM "
                "without weight search, fleet scope or fleet head")
    if not isinstance(model.get("high_power_release_calibration", False), bool):
        raise ValueError("high_power_release_calibration must be a boolean")
    if model.get("high_power_release_calibration", False):
        if (document["task"] != "day_ahead" or model_type not in tree_types
                or model["scope"] != "per_turbine"):
            raise ValueError(
                "High-power release calibration requires day-ahead per-turbine tree models")
        if model.get("ensemble", {}).get("online_aggregation") is not None:
            raise ValueError("High-power release calibration cannot use online ensemble aggregation")
    weight_scope = model.get("weight_scope", "turbine")
    if weight_scope not in ("turbine", "fleet"):
        raise ValueError("weight_scope must be 'turbine' or 'fleet'")
    if weight_scope == "fleet":
        if (model_type not in tree_types or model["scope"] != "per_turbine"
                or model["weight_mode"] != "guangxi_inverse_denominator_squared"
                or model.get("weight_search") or model.get("fleet_head")
                or document["task"] not in ("day_ahead", "medium_term")):
            raise ValueError(
                "Fleet weight scope requires weighted per-turbine tree models without weight search, "
                "fleet heads or lead-safe constraints")
        if len(document["data"]["turbines"]) < 1:
            raise ValueError("Fleet weight scope requires at least one registered turbine")
    if model.get("fleet_head") == "reconcile" and not (model.get("reconcile") and GFS_WIND_VARIABLES[0] in variables):
        raise ValueError("Fleet reconciliation requires OOF settings and the configured GFS wind speed")
    if model["scope"] == "pooled_normalized" and model_type not in tree_types:
        raise ValueError("Normalized pooled fitting requires a tree model")
    if model_type in sequence_types and (model["scope"] != "per_turbine" or model.get("fleet_head") == "direct"):
        raise ValueError("Day-sequence fitting expects a separate curve for each turbine")
    missing_aware = tree_types | sequence_types | {"day_transformer", "day_tide"}
    if features["missing_policy"] == "allow_feature_nan" and model_type not in missing_aware:
        raise ValueError("allow_feature_nan requires a missing-aware model")
    if model_type in {"weighted_curve", "physics_curve"} and not groups["wind_speed"]:
        raise ValueError("Curve models require wind_speed in the first feature column")
    if model.get("training_cleaning") and (model_type not in missing_aware or not groups["wind_speed"]):
        raise ValueError("Training cleaning requires a weighted model and wind_speed")
    if model_type == "physics_curve" and model["weight_mode"] != "uniform":
        raise ValueError("The physics curve supports uniform weights")
    if early := model.get("early_stopping"):
        if model_type != "lightgbm":
            raise ValueError("Early stopping is available for LightGBM")
        train_length = (windows.train_end_exclusive - windows.train_start).days
        if train_length <= early["inner_validation_days"] + windows.gap_days:
            raise ValueError("Early stopping needs an inner fold and gap within the training window")
    if model.get("weight_search") and (
        model_type != "lightgbm" or model["scope"] != "per_turbine" or not early or "reg_lambda" not in model["params"]
        or model["weight_mode"] != "guangxi_inverse_denominator_squared"
    ):
        raise ValueError("Weight search requires weighted per-turbine LightGBM, regularization and early stopping")
    if bounds := model.get("prediction_bounds_kw"):
        if model.get("clip_to_training_capacity"):
            raise ValueError("Use fixed prediction bounds or training-capacity clipping")
        if bounds.get("min", -float("inf")) > bounds.get("max", float("inf")):
            raise ValueError("Prediction bounds must be in increasing order")
    if model_type == "weighted_curve":
        required_params = {"curve_quantile_knots", "curve_degree", "ridge_alpha"}
    elif model_type == "physics_curve":
        required_params = {"cut_in_min", "cut_in_max", "rated_min", "rated_max",
                           "grid_step", "plateau_min", "plateau_max"}
    elif model_type == "day_torch":
        required_params = {"hidden_size", "epochs", "batch_size", "learning_rate", "random_state"}
    elif model_type == "day_ridge":
        required_params = {"alpha"}
    else:
        required_params = set()
    if missing := required_params.difference(model["params"]):
        raise ValueError(f"Missing {model_type} parameters: {sorted(missing)}")
    if ensemble := model.get("ensemble"):
        for member in ensemble["members"]:
            if member.get("ensemble"):
                raise ValueError("Nested ensembles are not supported")
            _validate_d1_config(document | {"model": member}, windows)
