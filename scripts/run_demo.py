"""演示：合成负载 + Weka 头样本子集各跑一遍事件仿真，输出 results/demo.json。

拟合为演示：无真实 GPU 实测日志。用已知真值 c_recompute_true 生成合成
「观测」TTFT（加确定性噪声），再用 fit_c_recompute 回收，error_report
在预测/观测之间计算。结果中 calibration_mode 明确标注 DEMO_SYNTHETIC。
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from cost_model import CostParams, error_report, fit_c_recompute  # noqa: E402
from event_simulator import EventSimulator  # noqa: E402
from kv_cache_simulator import generate_synthetic_trace  # noqa: E402
from weka_adapter import convert, parse_weka_jsonl  # noqa: E402

WEKA_HEAD = Path("/tmp/opencode/weka_head.jsonl")
C_RECOMPUTE_TRUE = 0.0022  # s/token，合成观测真值（演示用，非标定）


def synthetic_observed(rows):
    rng = random.Random(99)
    obs = []
    for r in rows:
        base = 0.05 + C_RECOMPUTE_TRUE * r["miss_tokens"] + rng.uniform(-0.002, 0.002)
        obs.append(max(base, 0.001))
    return obs


def run_block(name, trace, capacity, budget, max_seqs, block_tokens):
    sim = EventSimulator(capacity_blocks=capacity, block_tokens=block_tokens,
                         token_budget=budget, max_num_seqs=max_seqs)
    res = sim.run(trace)
    obs = synthetic_observed(res["per_request"])
    records = [{"miss_tokens": r["miss_tokens"], "ttft_s": o}
               for r, o in zip(res["per_request"], obs)]
    fit = fit_c_recompute(records)
    err = error_report(
        [r["ttft_pred_s"] for r in res["per_request"]], obs,
        load_label=name,
        block_align_loss_tokens=[r["tail_tokens"] for r in res["per_request"]],
    )
    return {"name": name, "params": CostParams().as_dict(),
            "fit_demo": fit, "error_vs_synthetic_observed": err,
            "summary": res["summary"], "per_request": res["per_request"]}


def main() -> int:
    blocks = []
    synth = generate_synthetic_trace()
    blocks.append(run_block("synthetic", synth, capacity=256, budget=512,
                            max_seqs=4, block_tokens=64))
    demo = {
        "repo": "aiht2027-3-5-vllm-simulator-cost",
        "calibration_mode": "DEMO_SYNTHETIC（无真实 GPU 实测日志，拟合仅演示）",
        "c_recompute_true_for_synthetic_observed": C_RECOMPUTE_TRUE,
        "blocks": blocks,
    }
    if WEKA_HEAD.exists():
        records, stats = parse_weka_jsonl(WEKA_HEAD)
        trace = convert(records)
        demo["weka_head_parse"] = stats
        demo["blocks"].append(run_block("weka_head", trace, capacity=4096,
                                        budget=4096, max_seqs=8, block_tokens=64))
    else:
        demo["weka_head_parse"] = {"exists": False, "note": "文件不存在，仅合成负载；见 synthetic_parameters"}
    demo["synthetic_parameters"] = {
        "source": "synthetic", "seed": 2027,
        "note": "generate_synthetic_trace 默认参数生成的合成轨迹，非真实轨迹",
    }
    out = REPO / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(demo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for b in demo["blocks"]:
        s, f, e = b["summary"], b["fit_demo"], b["error_vs_synthetic_observed"]
        print(f"[{b['name']}] n={s['n_requests']} hit_rate={s['hit_rate_blocks']:.4f} "
              f"steps={s['steps']} align_loss={s['block_align_loss_tokens']} | "
              f"fit c={f['c_recompute_s_per_token']:.6f} (true {C_RECOMPUTE_TRUE}) r2={f['r2']:.4f} | "
              f"err median={e['median_rel_err']:.4f} p90={e['p90_rel_err']:.4f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
