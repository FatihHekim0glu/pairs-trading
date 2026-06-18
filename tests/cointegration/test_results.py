"""Validation tests for the cointegration result dataclasses.

Each container validates its own invariants in ``__post_init__`` so that
consumers can trust them without re-checking. These tests build a valid
instance, then assert that violating each documented invariant raises.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs.cointegration.results import (
    BootstrapResult,
    CointegrationResult,
    JohansenResult,
    KPSSResult,
    PipelineResult,
    UnitRootResult,
)
from pairs.cointegration.results import (
    # Aliased so pytest does not try to collect the enum as a test class.
    TestDirection as Direction,
)


def _valid_eg() -> CointegrationResult:
    return CointegrationResult(
        stat=-3.5,
        pvalue=0.02,
        crit_values=(-3.9, -3.3, -3.0),
        direction_used=Direction.Y0_ON_Y1,
        beta=1.2,
        alpha=0.05,
        residuals=pd.Series([0.1, -0.2, 0.05]),
        autolag_used="aic",
        n_obs=250,
        pvalue_other_direction=0.03,
    )


def test_cointegration_result_valid() -> None:
    res = _valid_eg()
    assert res.method == "engle_granger"
    assert res.direction_used is Direction.Y0_ON_Y1


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("stat", np.inf, "stat must be finite"),
        ("pvalue", 1.5, "pvalue must be in"),
        ("pvalue_other_direction", -0.1, "other_direction"),
        ("n_obs", 0, "n_obs must be positive"),
    ],
)
def test_cointegration_result_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        stat=-3.5,
        pvalue=0.02,
        crit_values=(-3.9, -3.3, -3.0),
        direction_used=Direction.Y0_ON_Y1,
        beta=1.2,
        alpha=0.05,
        residuals=pd.Series([0.1, -0.2]),
        autolag_used="aic",
        n_obs=250,
        pvalue_other_direction=0.03,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        CointegrationResult(**kwargs)  # type: ignore[arg-type]


def test_cointegration_result_rejects_wrong_crit_count() -> None:
    with pytest.raises(ValueError, match="exactly three"):
        kwargs = dict(
            stat=-3.5,
            pvalue=0.02,
            crit_values=(-3.9, -3.3),
            direction_used=Direction.Y1_ON_Y0,
            beta=1.0,
            alpha=0.05,
            residuals=pd.Series([0.1]),
            autolag_used=None,
            n_obs=10,
            pvalue_other_direction=0.04,
        )
        CointegrationResult(**kwargs)  # type: ignore[arg-type]


def test_cointegration_result_rejects_non_series_residuals() -> None:
    with pytest.raises(TypeError, match="pandas Series"):
        kwargs = dict(
            stat=-3.5,
            pvalue=0.02,
            crit_values=(-3.9, -3.3, -3.0),
            direction_used=Direction.Y0_ON_Y1,
            beta=1.0,
            alpha=0.05,
            residuals=[0.1, 0.2],
            autolag_used=None,
            n_obs=10,
            pvalue_other_direction=0.04,
        )
        CointegrationResult(**kwargs)  # type: ignore[arg-type]


def _valid_johansen() -> JohansenResult:
    return JohansenResult(
        trace_stats=np.array([20.0, 5.0]),
        trace_crit_95=np.array([15.0, 3.8]),
        max_eig_stats=np.array([15.0, 5.0]),
        max_eig_crit_95=np.array([14.0, 3.8]),
        rank=1,
        eigenvectors=np.eye(2),
        n_obs=200,
    )


def test_johansen_result_valid() -> None:
    assert _valid_johansen().rank == 1


def test_johansen_rejects_negative_rank() -> None:
    with pytest.raises(ValueError, match="rank must be non-negative"):
        JohansenResult(
            trace_stats=np.array([1.0]),
            trace_crit_95=np.array([1.0]),
            max_eig_stats=np.array([1.0]),
            max_eig_crit_95=np.array([1.0]),
            rank=-1,
            eigenvectors=np.eye(1),
            n_obs=10,
        )


def test_johansen_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="trace statistic"):
        JohansenResult(
            trace_stats=np.array([1.0, 2.0]),
            trace_crit_95=np.array([1.0]),
            max_eig_stats=np.array([1.0]),
            max_eig_crit_95=np.array([1.0]),
            rank=0,
            eigenvectors=np.eye(1),
            n_obs=10,
        )


def test_johansen_rejects_max_eig_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="max-eigenvalue"):
        JohansenResult(
            trace_stats=np.array([1.0]),
            trace_crit_95=np.array([1.0]),
            max_eig_stats=np.array([1.0, 2.0]),
            max_eig_crit_95=np.array([1.0]),
            rank=0,
            eigenvectors=np.eye(1),
            n_obs=10,
        )


def test_johansen_rejects_nonpositive_nobs() -> None:
    with pytest.raises(ValueError, match="n_obs must be positive"):
        JohansenResult(
            trace_stats=np.array([1.0]),
            trace_crit_95=np.array([1.0]),
            max_eig_stats=np.array([1.0]),
            max_eig_crit_95=np.array([1.0]),
            rank=0,
            eigenvectors=np.eye(1),
            n_obs=0,
        )


def _valid_kpss() -> KPSSResult:
    return KPSSResult(
        stat=0.3,
        pvalue=0.1,
        pvalue_interpolated=True,
        crit_values={"5%": 0.463},
        nlags_used=4,
        is_stationary=True,
    )


def test_kpss_result_valid() -> None:
    assert _valid_kpss().is_stationary is True


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("stat", np.nan, "stat must be finite"),
        ("pvalue", 1.1, "pvalue must be in"),
        ("nlags_used", -1, "nlags_used must be non-negative"),
    ],
)
def test_kpss_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        stat=0.3,
        pvalue=0.1,
        pvalue_interpolated=False,
        crit_values={"5%": 0.463},
        nlags_used=4,
        is_stationary=True,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        KPSSResult(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("levels_pvalue", 1.2, "levels_pvalue"),
        ("diff_pvalue", -0.1, "diff_pvalue"),
        ("n_obs", 0, "n_obs must be positive"),
    ],
)
def test_unit_root_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        leg_name="AAA",
        levels_pvalue=0.6,
        diff_pvalue=0.01,
        is_i1=True,
        method="adf",
        n_obs=250,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        UnitRootResult(**kwargs)  # type: ignore[arg-type]


def test_unit_root_valid() -> None:
    res = UnitRootResult(
        leg_name="AAA",
        levels_pvalue=0.6,
        diff_pvalue=0.01,
        is_i1=True,
        method="adf",
        n_obs=250,
    )
    assert res.is_i1 is True


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("pvalue", 1.5, "pvalue must be in"),
        ("n_boot", 0, "n_boot must be positive"),
        ("block_length", 0, "block_length must be positive"),
    ],
)
def test_bootstrap_result_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        pvalue=0.04,
        n_boot=500,
        block_length=10,
        observed_stat=-3.1,
        null_stat_quantiles={0.95: -2.8},
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        BootstrapResult(**kwargs)  # type: ignore[arg-type]


def test_pipeline_result_rejects_bad_alpha() -> None:
    eg = _valid_eg()
    kpss = _valid_kpss()
    unit = UnitRootResult(
        leg_name="AAA",
        levels_pvalue=0.6,
        diff_pvalue=0.01,
        is_i1=True,
        method="adf",
        n_obs=250,
    )
    with pytest.raises(ValueError, match="alpha must lie in"):
        PipelineResult(
            eg=eg,
            johansen=None,
            kpss=kpss,
            leg0_unit_root=unit,
            leg1_unit_root=unit,
            cointegrated=True,
            alpha=1.0,
        )


def test_pipeline_result_valid() -> None:
    eg = _valid_eg()
    kpss = _valid_kpss()
    unit = UnitRootResult(
        leg_name="AAA",
        levels_pvalue=0.6,
        diff_pvalue=0.01,
        is_i1=True,
        method="adf",
        n_obs=250,
    )
    res = PipelineResult(
        eg=eg,
        johansen=_valid_johansen(),
        kpss=kpss,
        leg0_unit_root=unit,
        leg1_unit_root=unit,
        cointegrated=True,
        alpha=0.05,
    )
    assert res.cointegrated is True
    assert res.bootstrap is None
