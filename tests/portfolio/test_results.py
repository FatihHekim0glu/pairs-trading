"""Validation tests for the portfolio result and config dataclasses.

The portfolio layer validates risk-management knobs at construction time so a
bad setting cannot slip into a daily loop. These tests exercise every
documented invariant on the frozen containers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs._exceptions import InputError
from pairs.portfolio import (
    CapEvent,
    KillswitchEvent,
    OverlayConfig,
    PortfolioDiagnostics,
    PortfolioResult,
)

TS = pd.Timestamp("2021-03-01")


def test_cap_event_valid() -> None:
    ev = CapEvent(asof=TS, kind="sector_gross", pair_id="A-B", pre_weight=0.1, post_weight=0.05)
    assert ev.detail == {}


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("kind", "bogus", "unknown CapEvent kind"),
        ("pre_weight", np.inf, "pre_weight must be finite"),
        ("post_weight", np.nan, "post_weight must be finite"),
    ],
)
def test_cap_event_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(asof=TS, kind="max_pairs", pair_id="A-B", pre_weight=0.1, post_weight=0.05)
    kwargs[field] = value
    with pytest.raises(InputError, match=match):
        CapEvent(**kwargs)  # type: ignore[arg-type]


def test_killswitch_event_valid() -> None:
    ev = KillswitchEvent(
        asof=TS, trigger="dd_threshold", drawdown=0.12, gross_before=1.0, gross_after=0.5
    )
    assert ev.trigger == "dd_threshold"


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("trigger", "nope", "unknown KillswitchEvent trigger"),
        ("drawdown", np.inf, "drawdown must be finite"),
    ],
)
def test_killswitch_event_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(asof=TS, trigger="recover_half", drawdown=0.1, gross_before=1.0, gross_after=0.7)
    kwargs[field] = value
    with pytest.raises(InputError, match=match):
        KillswitchEvent(**kwargs)  # type: ignore[arg-type]


def _valid_diagnostics() -> PortfolioDiagnostics:
    idx = pd.RangeIndex(3)
    return PortfolioDiagnostics(
        n_eff=pd.Series([1.0, 1.5, 2.0], index=idx),
        sector_gross=pd.DataFrame({"tech": [0.1, 0.2, 0.3]}, index=idx),
        max_pair_corr=pd.Series([0.1, 0.2, 0.3], index=idx),
        avg_active_count=2.5,
    )


def test_portfolio_diagnostics_valid() -> None:
    assert _valid_diagnostics().avg_active_count == 2.5


def test_portfolio_diagnostics_rejects_non_series_neff() -> None:
    with pytest.raises(InputError, match="n_eff must be a pandas Series"):
        PortfolioDiagnostics(
            n_eff=[1.0, 2.0],  # type: ignore[arg-type]
            sector_gross=pd.DataFrame({"tech": [0.1]}),
            max_pair_corr=pd.Series([0.1]),
            avg_active_count=1.0,
        )


def test_portfolio_diagnostics_rejects_non_frame_sector() -> None:
    with pytest.raises(InputError, match="sector_gross must be a pandas DataFrame"):
        PortfolioDiagnostics(
            n_eff=pd.Series([1.0]),
            sector_gross=pd.Series([0.1]),  # type: ignore[arg-type]
            max_pair_corr=pd.Series([0.1]),
            avg_active_count=1.0,
        )


def test_portfolio_diagnostics_rejects_non_series_corr() -> None:
    with pytest.raises(InputError, match="max_pair_corr must be a pandas Series"):
        PortfolioDiagnostics(
            n_eff=pd.Series([1.0]),
            sector_gross=pd.DataFrame({"tech": [0.1]}),
            max_pair_corr=[0.1],  # type: ignore[arg-type]
            avg_active_count=1.0,
        )


def test_portfolio_diagnostics_rejects_negative_count() -> None:
    with pytest.raises(InputError, match="avg_active_count must be non-negative"):
        PortfolioDiagnostics(
            n_eff=pd.Series([1.0]),
            sector_gross=pd.DataFrame({"tech": [0.1]}),
            max_pair_corr=pd.Series([0.1]),
            avg_active_count=-1.0,
        )


def _valid_portfolio_result() -> PortfolioResult:
    idx = pd.RangeIndex(3)
    return PortfolioResult(
        equity=pd.Series([1.0, 1.01, 1.02], index=idx),
        returns=pd.Series([0.0, 0.01, 0.01], index=idx),
        gross_history=pd.Series([1.0, 1.0, 1.0], index=idx),
        weights_history=pd.DataFrame({"A-B": [0.5, 0.5, 0.5]}, index=idx),
        cap_events=[],
        killswitch_events=[],
        metrics={"sharpe": 1.2},
        diagnostics=_valid_diagnostics(),
    )


def test_portfolio_result_valid() -> None:
    assert _valid_portfolio_result().metrics["sharpe"] == 1.2


def test_portfolio_result_rejects_non_series_equity() -> None:
    with pytest.raises(InputError, match="equity must be a pandas Series"):
        PortfolioResult(
            equity=[1.0, 1.1],  # type: ignore[arg-type]
            returns=pd.Series([0.0, 0.1]),
            gross_history=pd.Series([1.0, 1.0]),
            weights_history=pd.DataFrame({"A-B": [0.5, 0.5]}),
            cap_events=[],
            killswitch_events=[],
            metrics={},
            diagnostics=_valid_diagnostics(),
        )


def test_portfolio_result_rejects_non_frame_weights() -> None:
    with pytest.raises(InputError, match="weights_history must be a pandas DataFrame"):
        PortfolioResult(
            equity=pd.Series([1.0, 1.1]),
            returns=pd.Series([0.0, 0.1]),
            gross_history=pd.Series([1.0, 1.0]),
            weights_history=pd.Series([0.5, 0.5]),  # type: ignore[arg-type]
            cap_events=[],
            killswitch_events=[],
            metrics={},
            diagnostics=_valid_diagnostics(),
        )


def test_portfolio_result_rejects_length_mismatch() -> None:
    with pytest.raises(InputError, match="same length"):
        PortfolioResult(
            equity=pd.Series([1.0, 1.1, 1.2]),
            returns=pd.Series([0.0, 0.1]),
            gross_history=pd.Series([1.0, 1.0]),
            weights_history=pd.DataFrame({"A-B": [0.5, 0.5]}),
            cap_events=[],
            killswitch_events=[],
            metrics={},
            diagnostics=_valid_diagnostics(),
        )


def test_overlay_config_defaults_valid() -> None:
    cfg = OverlayConfig()
    assert cfg.target_vol == 0.08
    assert cfg.vol_clip == (0.5, 1.5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"target_vol": 0.0}, "target_vol must be positive"),
        ({"vol_window": 1}, "vol_window must be > 1"),
        ({"vol_clip": (0.0, 1.5)}, "vol_clip must satisfy"),
        ({"vol_clip": (1.5, 0.5)}, "vol_clip must satisfy"),
        ({"dd_threshold": 0.0}, "dd_threshold must lie"),
        ({"dd_threshold": 1.0}, "dd_threshold must lie"),
        ({"dd_window": 1}, "dd_window must be > 1"),
        ({"ladder_days": 0}, "ladder_days must be positive"),
    ],
)
def test_overlay_config_rejects(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(InputError, match=match):
        OverlayConfig(**kwargs)
