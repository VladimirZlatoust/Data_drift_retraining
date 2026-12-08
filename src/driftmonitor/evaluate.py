"""CLI-обёртка только для оценки (дрейф + fairness + качество)."""

from __future__ import annotations


def main() -> None:
    import json

    from driftmonitor.data import load_split
    from driftmonitor.evidently_checks import (
        drift_report,
        extract_drifted_columns,
        predict_df,
        quality_report,
        target_drift_report,
    )
    from driftmonitor.fairness import evaluate_fairness
    from driftmonitor.train import load_model

    reference = load_split("reference")
    current = load_split("current")
    model = load_model()

    drift = drift_report(reference, current)
    target = target_drift_report(reference, current)
    quality = quality_report(reference, current, model)
    cur_pred, _ = predict_df(model, current)
    fairness = evaluate_fairness(current, cur_pred)

    print(
        json.dumps(
            {
                "drifted_columns": extract_drifted_columns(drift),
                "target_drift": target["metrics"],
                "quality": quality["metrics"],
                "fairness": fairness,
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
