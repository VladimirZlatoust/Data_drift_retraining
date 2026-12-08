"""Сквозной конвейер: разбивки -> модель -> оценка дрейфа/fairness -> экспорт метрик."""

from __future__ import annotations

import json
import time

from driftmonitor import config


def main() -> None:
    t0 = time.time()
    from driftmonitor.drift import build_splits

    split_summary = build_splits()
    print("Splits:", split_summary, flush=True)

    from driftmonitor.data import load_split
    from driftmonitor.evidently_checks import (
        drift_report,
        extract_drifted_columns,
        predict_df,
        quality_report,
        save_report,
        target_drift_report,
    )
    from driftmonitor.fairness import evaluate_fairness
    from driftmonitor.train import load_model

    reference = load_split("reference")
    current = load_split("current")
    model = load_model()

    drift = drift_report(reference, current)
    save_report(drift, "drift_report")
    drifted = extract_drifted_columns(drift)

    target = target_drift_report(reference, current)
    save_report(target, "target_drift_report")

    quality = quality_report(reference, current, model)
    save_report(quality, "quality_report")

    cur_pred, _ = predict_df(model, current)
    fairness = evaluate_fairness(current, cur_pred)

    result = {
        "splits": split_summary,
        "drifted_columns": drifted,
        "target_drift": target["metrics"],
        "quality": quality["metrics"],
        "fairness": fairness,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = config.ARTIFACTS_DIR / "pipeline_result.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
