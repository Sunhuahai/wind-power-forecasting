"""Prepare compact lazy-loadable WindDesk web assets (no data changed).

The pristine WindDesk 1.5 ``web/ultra-data.js`` embeds every base64-encoded
feature matrix in one JS literal (about 42 MB).  This step separates those
lossless binary payloads into ``web/data/ultra-x/<turbine>.f32`` and rewrites
``ultra-data.js`` with the same metadata/actuals but without the huge strings.
The engine decodes the original base64 into identical little-endian float32
bytes, so the binary files contain byte-for-byte the same IEEE-754 values.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

PREFIX = "const samples="
SAFE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def prepare(candidate: Path) -> dict:
    candidate = Path(candidate)
    web = candidate / "web"
    data = web / "ultra-data.js"
    if not data.is_file():
        return {"prepared": False, "reason": "缺少 web/ultra-data.js"}
    text = data.read_text(encoding="utf-8")
    if not text.startswith(PREFIX):
        raise ValueError("web/ultra-data.js 格式无法识别")
    payload = text[len(PREFIX):].rstrip()
    if not payload.endswith(";"):
        raise ValueError("web/ultra-data.js 缺少结束分号")
    samples = json.loads(payload[:-1])
    if not isinstance(samples, dict) or not samples:
        raise ValueError("web/ultra-data.js 模型数据为空")
    binary_dir = web / "data" / "ultra-x"
    binary_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    converted = []
    for key, block in samples.items():
        if not SAFE_KEY.fullmatch(str(key)):
            raise ValueError(f"无法识别的机号目录名: {key!r}")
        encoded = block.pop("x", None) if isinstance(block, dict) else None
        if not isinstance(encoded, str) or not encoded:
            continue
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) % 4:
            raise ValueError(f"{key} 特征二进制长度不是 float32 的整数倍")
        target = binary_dir / f"{key}.f32"
        temp = target.with_suffix(".f32.part")
        temp.write_bytes(raw)
        temp.replace(target)
        total += len(raw)
        converted.append(key)
    if not converted:
        return {"prepared": False, "reason": "已是懒加载格式"}
    core = PREFIX + json.dumps(samples, ensure_ascii=False, separators=(",", ":")) + ";"
    temp = data.with_suffix(".js.part")
    temp.write_text(core, encoding="utf-8")
    temp.replace(data)
    return {
        "prepared": True,
        "files": len(converted),
        "binary_bytes": total,
        "core_bytes": len(core.encode("utf-8")),
        "keys": converted,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.candidate), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
