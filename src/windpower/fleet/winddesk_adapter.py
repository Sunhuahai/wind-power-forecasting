"""Copy beside wind_inference.py and model.json. No external dependencies."""
import json
import sys
from datetime import date, datetime
from pathlib import Path

if __package__:
    from . import wind_inference as engine
else:
    import wind_inference as engine


class ForecastError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def algorithms():
    """Only expose algorithms with fitted models."""
    return [{"id": key, "name": name, "task": "day"} for key, name in engine.NAMES.items()]


def run(request, algorithm, *, target_day, as_of, minutes=60):
    """Return one display-ready series. as_of is the application's decision time."""
    if algorithm not in engine.NAMES:
        raise ForecastError("ALGORITHM", "请选择可用的日前算法")
    if type(minutes) is not int or minutes not in (15, 60):
        raise ForecastError("INTERVAL", "仅支持 60 或 15 分钟")
    if not isinstance(request, dict) or not isinstance(target_day, str) or not target_day:
        raise ForecastError("INPUT", "缺少请求或目标日")
    if request.get("target_day") != target_day:
        raise ForecastError("DAY", "气象目标日和界面选择不一致")
    try:
        received = engine._time(request["received_at"])
        decision = engine._time(as_of)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ForecastError("TIME", "请提供带时区的接收和出报时刻") from exc
    if received > decision:
        raise ForecastError("UNAVAILABLE", "出报时尚未收齐该批气象数据")
    try:
        result = engine.predict(dict(request, algorithm=algorithm, minutes=minutes))
    except (OSError, json.JSONDecodeError) as exc:
        raise ForecastError("MODEL", "无法读取模型，请检查 model.json") from exc
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError, IndexError) as exc:
        raise ForecastError("INPUT", f"请检查气象批次、时间顺序和风分量 ({exc})") from exc
    item = result["forecasts"][algorithm]
    c = item["confidence"]
    label = ("样本不足" if c["probability"] is None else
             f'历史达标率 {c["probability"]:.1%}（{c["hits"]}/{c["days"]} 天）')
    return dict(algorithm=algorithm, name=item["name"], target_day=target_day,
                issued_at=request["issued_at"], received_at=request["received_at"], as_of=as_of,
                task=result["task"], scope=result["scope"], unit=result["unit"],
                minutes=minutes, method=result["method"], event=result["event"],
                points=[dict(time=t, mw=v) for t, v in zip(result["stamps"], item["power"], strict=True)],
                confidence=c, confidence_text=label, disagreement_mw=result["disagreement_mw"])


def from_collection(output_dir, algorithm, *, target_day, as_of=None, minutes=60):
    """Use the requested day's atomic input snapshot, never a previous day's forecast."""
    try:
        if date.fromisoformat(target_day).isoformat() != target_day:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ForecastError("DAY", "目标日格式应为 YYYY-MM-DD") from exc
    path = Path(output_dir) / target_day / "request.json"
    try:
        request = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ForecastError("NOT_READY", "目标日暂无可用的采集结果") from exc
    except (OSError, ValueError) as exc:
        raise ForecastError("READ", "无法读取目标日气象文件") from exc
    if as_of is None:
        as_of = datetime.now(engine.BJ).isoformat()
    return run(request, algorithm, target_day=target_day, as_of=as_of, minutes=minutes)


def main():
    try:
        if sys.argv[1:] == ["--list"]:
            result = algorithms()
        else:
            payload = json.loads(sys.stdin.buffer.read())
            if not isinstance(payload, dict):
                raise TypeError
            result = run(**payload)
    except ForecastError as exc:
        print(json.dumps(dict(code=exc.code, message=str(exc))), file=sys.stderr)
        return 2
    except (TypeError, ValueError):
        print(json.dumps(dict(code="FORMAT", message="Invalid JSON or arguments")), file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
