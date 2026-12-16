"""块级 KV 缓存小内核（本仓自带）。

结构来源：课题 3.2 仓 ``aiht2027-3-2-agentic-kv-replay-simulator``
的 ``Request`` / ``block_owner`` / LRU 块记账设计（只读参考后在本仓
复刻的独立小内核，不 import 3.2 代码）。块 id 冒号前缀表归属，
如 ``shared:sys-0`` / ``session-1:xxx``；当前请求在用块不参与逐出。
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    """一轮请求：块序 + 到达时刻 + token 数（事件仿真用）。"""

    session_id: str
    turn_index: int
    prompt_blocks: tuple[str, ...]
    arrival_s: float = 0.0
    input_tokens: int | None = None
    output_tokens: int = 1


def block_owner(block_id: str) -> str:
    if not isinstance(block_id, str) or ":" not in block_id:
        raise ValueError(f"块 id 必须带归属前缀，实际得到: {block_id!r}")
    owner, name = block_id.split(":", 1)
    if not owner or not name:
        raise ValueError(f"块 id 的归属和块名都不能为空，实际得到: {block_id!r}")
    return owner


class BlockCache:
    """LRU 块缓存：只记账命中/未命中，逐出最久未用块（不在用块除外）。"""

    def __init__(self, capacity_blocks: int) -> None:
        if capacity_blocks < 0:
            raise ValueError(f"容量不能为负: {capacity_blocks}")
        self.capacity = capacity_blocks
        self._od: OrderedDict[str, None] = OrderedDict()
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._od)

    def lookup_and_insert(self, blocks: tuple[str, ...]) -> tuple[int, list[str]]:
        """返回 (命中块数, 未命中块列表)；未命中块按序插入，超容逐出。

        同轮重复块只算一次。同轮块全部豁免逐出；装不下者不入缓存。
        """
        uniq = list(dict.fromkeys(blocks))
        hits = 0
        missed: list[str] = []
        for b in uniq:
            if b in self._od:
                hits += 1
                self._od.move_to_end(b)
            else:
                missed.append(b)
        if self.capacity == 0:
            return hits, missed
        in_use = set(uniq)
        for b in missed:
            while len(self._od) >= self.capacity:
                victim = next((k for k in self._od if k not in in_use), None)
                if victim is None:
                    break
                del self._od[victim]
                self.evictions += 1
            if len(self._od) < self.capacity:
                self._od[b] = None
        return hits, missed


def generate_synthetic_trace(
    session_count: int = 12,
    turns_per_session: int = 6,
    shared_prefix_blocks: int = 8,
    session_prefix_blocks: int = 4,
    new_blocks_per_turn: int = 4,
    block_tokens: int = 64,
    arrival_interval_s: float = 0.5,
    output_tokens: int = 16,
    seed: int = 2027,
) -> list[Request]:
    """确定性合成轨迹：每轮 prompt = 共享前缀+会话前缀+历史块+本轮新块。"""
    rng = random.Random(seed)
    reqs: list[Request] = []
    t = 0.0
    for turn in range(turns_per_session):
        for s in range(session_count):
            sid = f"session-{s}"
            shared = [f"shared:sys-{i}" for i in range(shared_prefix_blocks)]
            prefix = [f"{sid}:prefix-{i}" for i in range(session_prefix_blocks)]
            hist: list[str] = []
            for u in range(turn):
                n = max(1, new_blocks_per_turn + rng.randint(-1, 1))
                hist += [f"{sid}:turn-{u}-block-{j}" for j in range(n)]
            n_new = max(1, new_blocks_per_turn + rng.randint(-1, 1))
            newb = [f"{sid}:turn-{turn}-block-{j}" for j in range(n_new)]
            prompt = tuple(shared + prefix + hist + newb)
            reqs.append(
                Request(
                    session_id=sid,
                    turn_index=turn,
                    prompt_blocks=prompt,
                    arrival_s=t,
                    input_tokens=len(prompt) * block_tokens,
                    output_tokens=output_tokens,
                )
            )
            t += arrival_interval_s
    return reqs
