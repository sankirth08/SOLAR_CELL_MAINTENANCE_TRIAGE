from src.solarguard.ranking import rank_cells

def test_rank_and_budget():
    rows = [
        {"cell_id": "a", "defect_probability": 0.3, "uncertainty": 0.01},
        {"cell_id": "b", "defect_probability": 0.9, "uncertainty": 0.02},
        {"cell_id": "c", "defect_probability": 0.7, "uncertainty": 0.2},
    ]
    out = rank_cells(rows, inspection_budget=2, uncertainty_threshold=0.1)
    assert out.iloc[0]["cell_id"] == "b"
    assert out["selected_today"].sum() == 2
    assert out.loc[out.cell_id == "c", "recommended_action"].iloc[0] == "Needs Manual Inspection"


def test_triage_categories_and_uncertainty_never_lower_risk():
    rows = [
        {"cell_id": "healthy", "defect_probability": 0.1, "uncertainty": 0.01},
        {"cell_id": "medium", "defect_probability": 0.4, "uncertainty": 0.01},
        {"cell_id": "high", "defect_probability": 0.7, "uncertainty": 0.01},
        {"cell_id": "critical", "defect_probability": 0.9, "uncertainty": 0.01},
        {"cell_id": "review", "defect_probability": 0.2, "uncertainty": 0.2},
    ]
    out = rank_cells(rows, inspection_budget=5, uncertainty_threshold=0.1)
    categories = out.set_index("cell_id")["recommended_action"].to_dict()
    assert categories == {
        "healthy": "Healthy",
        "medium": "Medium Priority",
        "high": "High Priority",
        "critical": "Critical",
        "review": "Needs Manual Inspection",
    }
    assert out.loc[out.cell_id == "review", "priority_score"].iloc[0] > 20


def test_invalid_probability_is_rejected():
    import pytest

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rank_cells(
            [{"cell_id": "bad", "defect_probability": 1.2, "uncertainty": 0.0}]
        )
