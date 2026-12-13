"""The API scoring service must agree with the Phase 3 engine and explainer."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow


def test_service_matches_phase3_engine() -> None:
    from retainiq.actions.recommend import default_engine
    from retainiq.service import ScoringService

    svc = ScoringService.load()
    eng = default_engine()
    ids = list(eng.features.index[:6])
    scores = svc.score(eng.features.loc[ids])
    for s in scores:
        ref = eng.score_plans(s.customer_id)
        ref = ref[ref["expected_net_value"] > 0].set_index("action")
        assert {p.action for p in s.plans} == set(ref.index)
        for p in s.plans:
            assert p.expected_net_value == pytest.approx(ref.loc[p.action, "expected_net_value"])
            assert p.cost == pytest.approx(ref.loc[p.action, "cost"])
        assert s.clv == pytest.approx(float(eng.clv.loc[s.customer_id]))
        nets = [p.expected_net_value for p in s.plans]
        assert nets == sorted(nets, reverse=True)
        single = svc.explainer.explain_row(eng.features.loc[[s.customer_id]])
        assert [d["feature"] for d in s.drivers] == [d["feature"] for d in single]
        assert np.allclose([d["shap"] for d in s.drivers], [d["shap"] for d in single])
        assert set(s.p_churn) == {3, 6, 12}
    curve = svc.survival_curve(eng.features.loc[ids[:2]])
    assert curve.shape == (2, 25) and np.allclose(curve[:, 0], 1.0)
    assert (np.diff(curve, axis=1) <= 1e-12).all()
