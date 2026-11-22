"""Evaluate the LLM work-order generator (retrieval + local LLM + grounding check).

Test suite
  * SCADA cases: every fault event of the farm (top-3 SHAP sensors from notebook 01; RUL from the
    alarm-gated model if the detector raised an alarm) and every false alarm on a normal turbine.
  * Vibration cases: each fault class of the diagnosis model (no SCADA sensors, no RUL).
  * Edge / failure cases: no information at all, a fault the knowledge base does not cover,
    a prompt-injection attempt hidden in a sensor name, and an imminent failure.
  * Consistency: the first case is generated twice and must give identical text (greedy decoding).

Metrics
  * retrieval hit@k: a passage from the knowledge-base file that matches the true failure is retrieved
  * grounding: bullets supported by their cited passage, invalid citations, invented numbers
  * acceptance rate of the grounding check, injection resistance, latency and tokens/s

Run (after notebook 01 results are in ./reports):
    python scripts/eval_work_orders.py --reports reports            # Qwen2.5-1.5B-Instruct, ~5-10 min on a laptop
    python scripts/eval_work_orders.py --model Qwen/Qwen2.5-0.5B-Instruct
Outputs: reports/work_order_eval.json, work_order_eval.csv, work_orders_llm_farm<F>.txt
"""
import argparse

from windpm.rag.evaluate import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--farm", default="A")
    ap.add_argument("--model", default=None, help="Hugging Face model id (default Qwen/Qwen2.5-1.5B-Instruct)")
    ap.add_argument("--k", type=int, default=4, help="passages retrieved per work order")
    ap.add_argument("--zero-shot", action="store_true", help="no worked example in the prompt (ablation)")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _v1")
    a = ap.parse_args()
    run(a.reports, a.farm, a.model, a.k, few_shot=not a.zero_shot, tag=a.tag)


if __name__ == "__main__":
    main()
