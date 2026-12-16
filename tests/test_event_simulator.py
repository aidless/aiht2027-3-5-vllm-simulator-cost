"""事件仿真守恒 + 拟合回收 + 误差口径手算。只用标准库。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from cost_model import error_report, fit_c_recompute, percentile  # noqa: E402
from event_simulator import EventSimulator  # noqa: E402
from kv_cache_simulator import Request, generate_synthetic_trace  # noqa: E402


class TestSchedulerConservation(unittest.TestCase):
    def test_budget_and_seqs_never_exceeded(self):
        trace = generate_synthetic_trace(session_count=6, turns_per_session=4)
        sim = EventSimulator(capacity_blocks=128, token_budget=256, max_num_seqs=3)
        res = sim.run(trace)
        for st in res["step_log"]:
            self.assertLessEqual(st["budget_used"], 256)
            self.assertLessEqual(st["running"], 3)
        self.assertEqual(sum(s["prefill_tokens"] for s in res["step_log"]),
                         res["summary"]["miss_tokens_total"])
        self.assertEqual(sum(s["decode_tokens"] for s in res["step_log"]),
                         sum(r["output_tokens"] for r in res["per_request"]))

    def test_fcfs_admission_order(self):
        # 同时到达、max_num_seqs=1：准入序应与输入序一致（queue_wait 单调不减段）
        reqs = [Request(session_id=f"s{i}", turn_index=0,
                        prompt_blocks=(f"s{i}:b0",), arrival_s=0.0, output_tokens=2)
                for i in range(4)]
        res = EventSimulator(capacity_blocks=16, token_budget=64, max_num_seqs=1).run(reqs)
        waits = [r["queue_wait_s"] for r in res["per_request"]]
        self.assertEqual(res["per_request"][0]["session_id"], "s0")
        self.assertTrue(all(waits[i] <= waits[i + 1] for i in range(3)), waits)
        self.assertTrue(all(r["ttft_pred_s"] is not None and r["finish_s"] >= r["ttft_pred_s"]
                            for r in res["per_request"]))

    def test_tail_tokens_align_loss(self):
        # input=70, 1 块*64 -> tail=6 恒重算
        req = Request(session_id="s0", turn_index=0, prompt_blocks=("shared:a",),
                      arrival_s=0.0, input_tokens=70, output_tokens=0)
        res = EventSimulator(capacity_blocks=4, token_budget=1024, max_num_seqs=2).run([req])
        row = res["per_request"][0]
        self.assertEqual(row["tail_tokens"], 6)
        self.assertEqual(row["miss_tokens"], 64 + 6)


class TestFitAndError(unittest.TestCase):
    def test_fit_recovers_linear_params(self):
        records = [(x, 0.05 + 0.002 * x) for x in (100, 500, 1000, 2000, 5000)]
        fit = fit_c_recompute(records)
        self.assertAlmostEqual(fit["c_recompute_s_per_token"], 0.002, places=12)
        self.assertAlmostEqual(fit["intercept_s"], 0.05, places=12)
        self.assertAlmostEqual(fit["r2"], 1.0, places=12)

    def test_error_report_hand_calc(self):
        # rel err = (pred-act)/act = [0.1, -0.1, 0.0, 0.2] -> sorted [-.1,0,.1,.2]
        # median (type-7, n=4): pos=1.5 -> 0*0.5+0.1*0.5=0.05
        # p90: pos=2.7 -> 0.1*0.3+0.2*0.7=0.17
        rep = error_report([11.0, 9.0, 10.0, 12.0], [10.0, 10.0, 10.0, 10.0],
                           load_label="hand", block_align_loss_tokens=[3, 4])
        self.assertEqual(rep["n"], 4)
        self.assertAlmostEqual(rep["median_rel_err"], 0.05, places=12)
        self.assertAlmostEqual(rep["p90_rel_err"], 0.17, places=12)
        self.assertEqual(rep["block_align_loss_tokens"], 7)
        self.assertAlmostEqual(percentile([0, 10], 0.25), 2.5, places=12)


if __name__ == "__main__":
    unittest.main()
