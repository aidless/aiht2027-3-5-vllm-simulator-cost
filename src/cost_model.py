"""成本模型：5 参数占位 + c_recompute 最小二乘标定 + 误差报告。

参数（单位均为仿真秒，默认值是「未标定」占位，不是实测值）：
- c_recompute: 每 token 重算（prefill）成本 [s/token]
- c_hit: 每命中块取数成本 [s/block]（L1 近似，单级占位）
- c_sched: 每调度步固定开销 [s/step]
- c_decode: 每 decode 步成本 [s/step]（批内并行，一步一块）
- c_queue: 排队近似系数（当前事件仿真用显式队列，保留占位=0）

标定口径（档案 simulator-cluster.md §4）：冷启动日志 TTFT ≈ a + c_recompute*miss_tokens，
最小二乘拟合斜率。无真实 GPU 日志时本函数只做演示，调用方必须标注。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostParams:
    c_recompute: float = 0.001  # s/token，未标定占位
    c_hit: float = 0.00005  # s/block，未标定占位
    c_sched: float = 0.0002  # s/step，未标定占位
    c_decode: float = 0.01  # s/decode-step，未标定占位
    c_queue: float = 0.0  # 占位，事件仿真用显式队列不用此参数

    def as_dict(self, calibrated: bool = False) -> dict:
        return {
            "c_recompute_s_per_token": self.c_recompute,
            "c_hit_s_per_block": self.c_hit,
            "c_sched_s_per_step": self.c_sched,
            "c_decode_s_per_step": self.c_decode,
            "c_queue": self.c_queue,
            "calibrated": calibrated,
            "note": "默认值未标定" if not calibrated else "含拟合值，见 fit 记录",
        }


def fit_c_recompute(records) -> dict:
    """最小二乘拟合 TTFT = intercept + c_recompute * miss_tokens。

    records: 可迭代的 (miss_tokens, ttft_s) 二元组或 dict
    {miss_tokens, ttft_s}。返回 slope/intercept/r2/n；样本<2 或方差为0 抛错。
    纯标准库闭式解（两参数线性回归），与 numpy.polyfit 结果一致。
    """
    xs: list[float] = []
    ys: list[float] = []
    for r in records:
        if isinstance(r, dict):
            xs.append(float(r["miss_tokens"]))
            ys.append(float(r["ttft_s"]))
        else:
            xs.append(float(r[0]))
            ys.append(float(r[1]))
    n = len(xs)
    if n < 2:
        raise ValueError(f"拟合至少需要 2 条记录，实际 {n}")
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("miss_tokens 无方差，斜率不可辨识")
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "c_recompute_s_per_token": slope,
        "intercept_s": intercept,
        "r2": r2,
        "n": n,
        "method": "ols_ttft_on_miss_tokens",
    }


def percentile(values, q: float) -> float:
    """线性插值百分位（type-7，与 numpy.percentile 默认一致），手算可验。"""
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q 必须在 [0,1]: {q}")
    s = sorted(values)
    if not s:
        raise ValueError("空序列无百分位")
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] * (1 - frac) + s[hi] * frac)


def error_report(predicted, actual, load_label: str = "", block_align_loss_tokens=None) -> dict:
    """相对误差报告：rel_err=(pred-actual)/actual，报中位/P90/样本量/负载档。

    block_align_loss_tokens 单列（块对齐折损），不并入命中率口径。
    actual 为 0 的样本计数剔除并单列 skipped_zero_actual。
    """
    pred = list(predicted)
    act = list(actual)
    if len(pred) != len(act) or not pred:
        raise ValueError(f"pred/actual 长度须相等且非空: {len(pred)} vs {len(act)}")
    rel = [(p - a) / a for p, a in zip(pred, act) if a != 0]
    skipped = len(pred) - len(rel)
    if not rel:
        raise ValueError("actual 全为 0，相对误差不可定义")
    return {
        "load_label": load_label,
        "n": len(rel),
        "skipped_zero_actual": skipped,
        "median_rel_err": percentile(rel, 0.5),
        "p90_rel_err": percentile(rel, 0.9),
        "mean_rel_err": sum(rel) / len(rel),
        "median_abs_rel_err": percentile([abs(x) for x in rel], 0.5),
        "block_align_loss_tokens": (
            None if block_align_loss_tokens is None else int(sum(block_align_loss_tokens))
        ),
    }
