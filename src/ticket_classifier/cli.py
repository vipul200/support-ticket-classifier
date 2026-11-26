"""Command-line entry point.

    python -m ticket_classifier.cli train         # train + evaluate + promotion gate
    python -m ticket_classifier.cli classify "I was charged twice"
    python -m ticket_classifier.cli eval-hybrid   # end-to-end ML + Claude eval on holdout
"""

from __future__ import annotations

import argparse
import json
import sys

from ticket_classifier import evaluate as ev
from ticket_classifier import llm
from ticket_classifier.config import get_settings
from ticket_classifier.hybrid import HybridClassifier
from ticket_classifier.model import load, load_csv, save, train
from ticket_classifier.preprocess import mask_pii


def cmd_train(_: argparse.Namespace) -> int:
    s = get_settings()
    train_path, holdout_path = s.data_dir / "tickets.csv", s.data_dir / "tickets_holdout.csv"
    texts, labels = load_csv(train_path)
    pipe = train(texts, labels)
    h_texts, h_labels = load_csv(holdout_path)
    metrics = ev.evaluate(pipe, h_texts, h_labels, s.llm_escalation_threshold)
    ev.write_report(metrics, s.artifacts_dir / "classifier_eval.json")

    print(f"train n={len(texts)}  holdout n={metrics['n']}")
    print(f"holdout accuracy={metrics['holdout_accuracy']} (95% CI {metrics['holdout_accuracy_ci95']})"
          f"  macro-F1={metrics['holdout_macro_f1']}")
    print(f"auto-routed (conf>={s.llm_escalation_threshold}): coverage="
          f"{metrics['auto_routed_coverage']}  accuracy={metrics['auto_routed_accuracy']} "
          f"(95% CI {metrics['auto_routed_accuracy_ci95']})")
    print("per-class:", json.dumps(metrics["per_class"]))
    print("confusion matrix (rows=true):")
    for label, row in zip(metrics["confusion_matrix"]["labels"], metrics["confusion_matrix"]["matrix"]):
        print(f"  {label:<16} {row}")
    print("threshold curve:", metrics["threshold_curve"])
    print(f"{len(metrics['errors'])} misclassified (see artifacts/classifier_eval.json)")

    failures = ev.check_gates(metrics)
    if failures:
        print("PROMOTION GATES FAILED - model not saved:", failures, file=sys.stderr)
        return 1
    path = save(pipe, s.artifacts_dir, train_path, {k: metrics[k] for k in ev.PROMOTION_GATES})
    print(f"gates passed; saved {path}")
    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    try:
        pipe, meta = load(get_settings().artifacts_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(HybridClassifier(pipe, meta).classify(args.text).to_dict(), indent=2))
    return 0


def cmd_eval_hybrid(_: argparse.Namespace) -> int:
    """End-to-end eval of ML + LLM escalation on the holdout (calls the LLM for hard cases)."""
    s = get_settings()
    pipe, meta = load(s.artifacts_dir)
    clf = HybridClassifier(pipe, meta)
    texts, labels = load_csv(s.data_dir / "tickets_holdout.csv")
    results = [clf.classify(t) for t in texts]
    correct = sum(r.label == y for r, y in zip(results, labels))
    by_src: dict[str, list[bool]] = {}
    for r, y in zip(results, labels):
        by_src.setdefault(r.source, []).append(r.label == y)
    lo, hi = ev.wilson_interval(correct, len(labels))
    print(f"LLM enabled: {llm.llm_enabled()}  model: {s.model}")
    print(f"end-to-end accuracy: {correct}/{len(labels)} = {correct / len(labels):.3f} (95% CI {lo}-{hi})")
    for src, oks in by_src.items():
        print(f"  {src}: n={len(oks)} accuracy={sum(oks) / len(oks):.3f}")
    print(f"flagged for human review: {sum(r.needs_human_review for r in results)}/{len(labels)}")
    for t, y, r in zip(texts, labels, results):
        if r.label != y:
            print(f"  MISS [{r.source} {r.confidence}] true={y} pred={r.label}: {mask_pii(t)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ticket_classifier")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").set_defaults(fn=cmd_train)
    c = sub.add_parser("classify")
    c.add_argument("text")
    c.set_defaults(fn=cmd_classify)
    sub.add_parser("eval-hybrid").set_defaults(fn=cmd_eval_hybrid)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
