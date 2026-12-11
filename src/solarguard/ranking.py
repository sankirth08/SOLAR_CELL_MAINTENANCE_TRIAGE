import numpy as np
import pandas as pd


def _triage_category(probability, uncertainty, uncertainty_threshold):
    if uncertainty >= uncertainty_threshold:
        return "Needs Manual Inspection"
    if probability >= 0.8:
        return "Critical"
    if probability >= 0.6:
        return "High Priority"
    if probability >= 0.3:
        return "Medium Priority"
    return "Healthy"


def rank_cells(records, inspection_budget=100, uncertainty_threshold=0.08):
    """Create a transparent, probability-first maintenance worklist."""
    frame = pd.DataFrame(records).copy()
    if frame.empty:
        return frame
    required = {"defect_probability", "uncertainty"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Inspection records are missing required fields: {sorted(missing)}")
    if not np.isfinite(uncertainty_threshold) or uncertainty_threshold < 0:
        raise ValueError("uncertainty_threshold must be finite and non-negative.")
    if inspection_budget < 0:
        raise ValueError("inspection_budget must be non-negative.")

    frame["defect_probability"] = pd.to_numeric(frame["defect_probability"], errors="raise")
    frame["uncertainty"] = pd.to_numeric(frame["uncertainty"], errors="raise")
    values = frame[["defect_probability", "uncertainty"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Defect probabilities and uncertainty values must be finite.")
    if ((frame["defect_probability"] < 0) | (frame["defect_probability"] > 1)).any():
        raise ValueError("defect_probability values must be in [0, 1].")
    if (frame["uncertainty"] < 0).any():
        raise ValueError("uncertainty values must be non-negative.")

    frame["estimated_severity"] = pd.cut(
        frame["defect_probability"],
        bins=[-0.001, 0.3, 0.6, 0.8, 1.0],
        labels=["Low", "Moderate", "High", "Very high"],
        include_lowest=True,
    ).astype(str)
    frame["recommended_action"] = [
        _triage_category(probability, uncertainty, uncertainty_threshold)
        for probability, uncertainty in zip(frame["defect_probability"], frame["uncertainty"])
    ]
    # Uncertainty can increase review urgency but can never lower the predicted risk.
    frame["priority_score"] = (
        frame["defect_probability"] * 100
        + frame["uncertainty"].clip(upper=0.5) * 20
    )
    frame = frame.sort_values(
        ["priority_score", "defect_probability", "uncertainty"],
        ascending=[False, False, False],
        kind="stable",
    ).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["selected_today"] = frame["rank"] <= int(inspection_budget)
    return frame
