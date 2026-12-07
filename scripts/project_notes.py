"""Validate and prepare exact MCP patch_note replacements for the project vault."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAIN = "refs/heads/main"
VAULT_DIR = Path("01_Projects/Wind-Power-Forecasting")
NOTE_NAMES = (
    "00_project-overview.md", "01_core-algorithm.md", "02_experiments-and-results.md",
    "03_current-progress.md", "04_next-plan.md",
)
CORE_SOURCES = (
    "README.md", "docs/README.md", "docs/研究记录/f01-data-audit.md",
    "docs/研究记录/f01-evaluation-protocol.md", "docs/研究记录/f01-baseline-first-round.md",
)
WEEK_LINK = re.compile(r"\]\(((\d{4})-W(\d{2})(?:（[^/]+）)?/00_本周总览\.md)\)")
SIGNATURE = re.compile(r'^managed_sha256: "?([0-9a-f]{64})"?\n', re.MULTILINE)
COMMIT = re.compile(r'^source_commit: "?([0-9a-f]{40})"?$', re.MULTILINE)
SOURCES = re.compile(r"^sources:\n(?:  - [^\n]+\n)+", re.MULTILINE)


def _git(*arguments: str) -> str:
    return subprocess.check_output(["git", *arguments], encoding="utf-8").strip()


def core_sources() -> tuple[str, ...]:
    candidates = WEEK_LINK.findall(_git("show", f"{MAIN}:周进展/README.md"))
    paths = _git("-c", "core.quotePath=false", "ls-tree", "-r", "--name-only", MAIN).splitlines()
    for relative, _, _ in sorted(candidates, key=lambda match: match[1:], reverse=True):
        weekly = f"周进展/{relative}"
        if weekly in paths:
            return (*CORE_SOURCES, weekly)
    raise ValueError("文档索引没有指向本地 main 上已提交的周总览")


def _render(metadata: str, body: str) -> str:
    return f"---\n{metadata}---\n{body}"


def _hash(metadata: str, body: str) -> str:
    unsigned = _render(SIGNATURE.sub("", metadata), body).replace("\r\n", "\n")
    return hashlib.sha256(unsigned.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SignedNote:
    original: str
    metadata: str
    body: str
    source_commit: str

    @classmethod
    def parse(cls, original: str) -> SignedNote:
        normalized = original.replace("\r\n", "\n")
        parts = re.split(r"^---\n", normalized, maxsplit=2, flags=re.MULTILINE)
        if len(parts) != 3 or parts[0]:
            raise ValueError("缺少开头的 YAML 属性")
        _, metadata, body = parts
        signatures = SIGNATURE.findall(metadata)
        if signatures != [_hash(metadata, body)]:
            raise ValueError("managed_sha256 校验不符")
        revisions = COMMIT.findall(metadata)
        if len(revisions) != 1 or not SOURCES.search(metadata):
            raise ValueError("缺少唯一的 source_commit 或 sources")
        if "type: project-core-note\n" not in metadata or "source_repository: wind-power-forecasting\n" not in metadata:
            raise ValueError("笔记类型或仓库标识不符")
        return cls(original, metadata, body, revisions[0])

    def changed_sources(self, allowed: tuple[str, ...]) -> list[str]:
        ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", self.source_commit, MAIN],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ancestry.returncode:
            raise ValueError("source_commit 不在本地 main 历史中")
        return _git("-c", "core.quotePath=false", "diff", "--name-only", self.source_commit,
                    MAIN, "--", *allowed).splitlines()

    def replacement(self, body: str, sources: tuple[str, ...], commit: str) -> str:
        metadata = COMMIT.sub(f'source_commit: "{commit}"', self.metadata)
        entries = "".join(f"  - {json.dumps(path, ensure_ascii=False)}\n" for path in sources)
        metadata = SOURCES.sub(lambda _: "sources:\n" + entries, metadata)
        digest = _hash(metadata, body)
        metadata = SIGNATURE.sub(f'managed_sha256: "{digest}"\n', metadata)
        return _render(metadata, body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vault_root", type=Path)
    parser.add_argument("--note", choices=NOTE_NAMES)
    parser.add_argument("--body", type=Path, help="UTF-8 新正文，含属性分隔符后的空行")
    parser.add_argument("--source", action="append", default=[], help="该篇实际使用的仓库相对路径")
    args = parser.parse_args()
    allowed = core_sources()
    if args.body and (not args.note or not args.source or not set(args.source).issubset(allowed)):
        parser.error("--body 需要 --note 和白名单内的 --source")

    report = {}
    for name in (args.note,) if args.note else NOTE_NAMES:
        relative = VAULT_DIR / name
        try:
            original = (args.vault_root / relative).read_bytes().decode("utf-8")
            note = SignedNote.parse(original)
            changed = note.changed_sources(allowed)
            if args.body and changed:
                body = args.body.read_text(encoding="utf-8")
                if body != note.body:
                    replacement = note.replacement(body, tuple(args.source), _git("rev-parse", MAIN))
                    print(json.dumps({"path": relative.as_posix(), "oldString": original,
                                      "newString": replacement}, ensure_ascii=False))
                    return 0
            report[name] = {"source_commit": note.source_commit, "changed_sources": changed}
        except (ValueError, OSError) as exc:
            report[name] = {"conflict": str(exc)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any("conflict" in item for item in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
