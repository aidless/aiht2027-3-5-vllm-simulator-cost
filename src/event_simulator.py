"""事件级推理仿真：continuous batching 简化为 token-budget 步进调度。

调度口径（写死，简化声明）：
- FCFS 准入：按到达序进入等待队列，running 数不超过 max_num_seqs；
- 每步 token budget：先按准入序分给 prefill（chunked，可跨步），余量分给
  decode（每请求每步至多 1 token）；一步时长 = c_sched + c_recompute*本步
  prefill token + c_decode（本步有 decode 时）+ c_hit*本步新准入命中块；
- 命中在准入时一次性结算并插入缓存（真实引擎边算边插，此处为简化，
  同步准入序决定命中归属）；尾块 token（input - 块数*block_tokens，
  0..63）恒重算、不入缓存，单列 align loss；
- TTFT = prefill 完成时刻 - 到达时刻；output_tokens=0 时完成即 TTFT 时刻。
守恒不变式：每步 budget_used<=token_budget、running<=max_num_seqs、
全部 prefill token 之和 = Σ miss_tokens、decode token 之和 = Σ output。
"""

from __future__ import annotations

from cost_model import CostParams
from kv_cache_simulator import BlockCache, Request


class _Job:
    __slots__ = ("req", "idx", "prefill_remaining", "decode_remaining",
                 "hit_blocks", "miss_blocks", "miss_tokens", "tail_tokens",
                 "admitted_at", "ttft_s", "finish_s", "prefill_steps")

    def __init__(self, req: Request, idx: int):
        self.req = req
        self.idx = idx
        self.prefill_remaining = 0
        self.decode_remaining = req.output_tokens
        self.hit_blocks = 0
        self.miss_blocks = 0
        self.miss_tokens = 0
        self.tail_tokens = 0
        self.admitted_at = None
        self.ttft_s = None
        self.finish_s = None
        self.prefill_steps = 0


class EventSimulator:
    def __init__(self, capacity_blocks: int, block_tokens: int = 64,
                 token_budget: int = 2048, max_num_seqs: int = 8,
                 cost: CostParams | None = None):
        if token_budget < 1 or max_num_seqs < 1:
            raise ValueError(f"token_budget/max_num_seqs 必须>=1: {token_budget}/{max_num_seqs}")
        self.cache = BlockCache(capacity_blocks)
        self.block_tokens = block_tokens
        self.token_budget = token_budget
        self.max_num_seqs = max_num_seqs
        self.cost = cost or CostParams()

    def _admit(self, job: _Job, now: float) -> float:
        uniq = list(dict.fromkeys(job.req.prompt_blocks))
        hits, missed = self.cache.lookup_and_insert(job.req.prompt_blocks)
        job.hit_blocks = hits
        job.miss_blocks = len(missed)
        tail = 0
        if job.req.input_tokens is not None:
            tail = max(0, job.req.input_tokens - len(uniq) * self.block_tokens)
        job.tail_tokens = tail
        job.miss_tokens = job.miss_blocks * self.block_tokens + tail
        job.prefill_remaining = job.miss_tokens
        job.admitted_at = now
        return self.cost.c_hit * hits

    def run(self, requests: list[Request]) -> dict:
        ordered = [r for _, r in sorted(enumerate(requests), key=lambda p: (p[1].arrival_s, p[0]))]
        jobs = [_Job(r, i) for i, r in enumerate(ordered)]
        waiting = list(jobs)
        running: list[_Job] = []
        now = float(ordered[0].arrival_s) if ordered else 0.0
        step_log: list[dict] = []
        step = 0
        max_steps = 10_000_000

        while waiting or running:
            step += 1
            if step > max_steps:
                raise RuntimeError("步数超上限，调度未收敛")
            # 准入（FCFS：只看队首到达时刻）
            hit_cost_this_step = 0.0
            while waiting and len(running) < self.max_num_seqs and waiting[0].req.arrival_s <= now:
                job = waiting.pop(0)
                hit_cost_this_step += self._admit(job, now)
                running.append(job)
            if not running:
                now = waiting[0].req.arrival_s
                continue

            budget = self.token_budget
            prefill_tokens = 0
            decode_tokens = 0
            finished_ttft: list[_Job] = []
            for job in running:  # prefill 按准入序
                if budget <= 0:
                    break
                if job.prefill_remaining > 0:
                    alloc = min(job.prefill_remaining, budget)
                    job.prefill_remaining -= alloc
                    budget -= alloc
                    prefill_tokens += alloc
                    job.prefill_steps += 1
                    if job.prefill_remaining == 0:
                        finished_ttft.append(job)
            for job in running:  # decode 每步每请求至多 1 token
                if budget <= 0:
                    break
                if job.prefill_remaining == 0 and job.decode_remaining > 0:
                    job.decode_remaining -= 1
                    budget -= 1
                    decode_tokens += 1

            used = prefill_tokens + decode_tokens
            duration = hit_cost_this_step
            if used > 0:
                duration += self.cost.c_sched + self.cost.c_recompute * prefill_tokens
                if decode_tokens > 0:
                    duration += self.cost.c_decode
            end = now + duration
            for job in finished_ttft:
                job.ttft_s = end - job.req.arrival_s
            still: list[_Job] = []
            for job in running:
                if job.prefill_remaining == 0 and job.decode_remaining == 0:
                    if job.ttft_s is None:
                        job.ttft_s = end - job.req.arrival_s
                    job.finish_s = end
                else:
                    still.append(job)
            running = still
            step_log.append({
                "step": step, "start_s": now, "end_s": end,
                "budget_used": used, "prefill_tokens": prefill_tokens,
                "decode_tokens": decode_tokens, "running": len(running),
            })
            now = end

        rows = [{
            "session_id": j.req.session_id, "turn_index": j.req.turn_index,
            "arrival_s": j.req.arrival_s, "input_tokens": j.req.input_tokens,
            "output_tokens": j.req.output_tokens,
            "hit_blocks": j.hit_blocks, "miss_blocks": j.miss_blocks,
            "miss_tokens": j.miss_tokens, "tail_tokens": j.tail_tokens,
            "queue_wait_s": (j.admitted_at - j.req.arrival_s) if j.admitted_at is not None else None,
            "ttft_pred_s": j.ttft_s, "finish_s": j.finish_s,
            "prefill_steps": j.prefill_steps,
        } for j in jobs]
        total_blocks = sum(r["hit_blocks"] + r["miss_blocks"] for r in rows)
        return {
            "per_request": rows,
            "step_log": step_log,
            "summary": {
                "n_requests": len(rows),
                "total_blocks": total_blocks,
                "hit_blocks": sum(r["hit_blocks"] for r in rows),
                "miss_blocks": sum(r["miss_blocks"] for r in rows),
                "hit_rate_blocks": (sum(r["hit_blocks"] for r in rows) / total_blocks) if total_blocks else 0.0,
                "miss_tokens_total": sum(r["miss_tokens"] for r in rows),
                "block_align_loss_tokens": sum(r["tail_tokens"] for r in rows),
                "evictions": self.cache.evictions,
                "steps": len(step_log),
                "makespan_s": (max((r["finish_s"] or 0.0) for r in rows) - rows[0]["arrival_s"]) if rows else 0.0,
                "capacity_blocks": self.cache.capacity,
                "token_budget": self.token_budget,
                "max_num_seqs": self.max_num_seqs,
            },
        }
