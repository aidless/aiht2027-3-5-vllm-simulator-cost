"""公开 Weka 头样本 -> 本仓 Request 的最小适配（独立复刻版）。

块名加轨迹命名空间（<traj>:h<hash>），跨轨迹首请求共现的 hash 记
``shared:h<hash>``；末行截断残片丢弃计数，中间行坏 JSON 抛错。
设计对齐 3.2 仓 weka_adapter（只读参考），代码在本仓自带。
"""

from __future__ import annotations

import json
from pathlib import Path

from kv_cache_simulator import Request


def parse_weka_jsonl(path) -> tuple[list[dict], dict]:
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    records, truncated = [], 0
    for i, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            if i == len(lines) - 1:
                truncated += 1
                break
            raise ValueError(f"第 {i+1} 行坏 JSON: {e}") from e
        if not isinstance(rec, dict):
            raise ValueError(f"第 {i+1} 行不是对象")
        records.append(rec)
    return records, {
        "source_path": str(path),
        "nonempty_lines": len(lines),
        "parsed_records": len(records),
        "truncated_lines_discarded": truncated,
        "total_requests": sum(len(r.get("requests") or []) for r in records),
    }


def shared_hashes(records) -> set[int]:
    seen: dict[int, set[str]] = {}
    for r in records:
        reqs = r.get("requests") or []
        if not r.get("id") or not reqs:
            continue
        for h in set(reqs[0].get("hash_ids") or []):
            seen.setdefault(int(h), set()).add(str(r["id"]))
    return {h for h, ts in seen.items() if len(ts) >= 2}


def convert(records) -> list[Request]:
    shared = shared_hashes(records)
    out: list[Request] = []
    for r in records:
        tid = str(r["id"])
        turn = 0
        for req in r.get("requests") or []:
            blocks = tuple(
                f"shared:h{int(h)}" if int(h) in shared else f"{tid}:h{int(h)}"
                for h in (req.get("hash_ids") or [])
            )
            out.append(
                Request(
                    session_id=tid,
                    turn_index=turn,
                    prompt_blocks=blocks,
                    arrival_s=float(req.get("t") or 0.0),
                    input_tokens=req.get("in") if isinstance(req.get("in"), int) else None,
                    output_tokens=int(req.get("out") or 1),
                )
            )
            turn += 1
    out.sort(key=lambda q: q.arrival_s)
    return out
