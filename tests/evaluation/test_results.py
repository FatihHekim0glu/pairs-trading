"""Validation tests for the evaluation result dataclasses.

The evaluation containers enforce probability ranges, ordering of confidence
bounds, and non-negative counts. These tests lock those documented invariants
in place by constructing valid instances and asserting that each violation
raises.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pairs.evaluation.results import (
    BootstrapCI,
    CPCVResult,
    DSRResult,
    MemmelResult,
    PBOResult,
    ProtocolReport,
    SPAResult,
    WalkForwardResult,
)


def _valid_walk_forward() -> WalkForwardResult:
    return WalkForwardResult(
        oos_returns=pd.Series([0.01, -0.02, 0.005]),
        fold_count=3,
        fold_starts=(pd.Timestamp("2020-01-01"),),
        fold_ends=(pd.Timestamp("2020-06-30"),),
        oos_sharpe=0.8,
        sharpe_ci_low=0.2,
        sharpe_ci_high=1.4,
        purge_days=5,
        embargo_days=2,
    )


def test_walk_forward_valid() -> None:
    assert _valid_walk_forward().fold_count == 3


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("fold_count", -1, "fold_count"),
        ("purge_days", -1, "purge_days"),
        ("embargo_days", -1, "embargo_days"),
    ],
)
def test_walk_forward_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        oos_returns=pd.Series([0.01]),
        fold_count=3,
        fold_starts=(),
        fold_ends=(),
        oos_sharpe=0.8,
        sharpe_ci_low=0.2,
        sharpe_ci_high=1.4,
        purge_days=5,
        embargo_days=2,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        WalkForwardResult(**kwargs)  # type: ignore[arg-type]


def test_walk_forward_rejects_inverted_ci() -> None:
    with pytest.raises(ValueError, match="sharpe_ci_low"):
        WalkForwardResult(
            oos_returns=pd.Series([0.01]),
            fold_count=1,
            fold_starts=(),
            fold_ends=(),
            oos_sharpe=0.8,
            sharpe_ci_low=1.0,
            sharpe_ci_high=0.5,
            purge_days=0,
            embargo_days=0,
        )


def test_walk_forward_rejects_non_series() -> None:
    with pytest.raises(TypeError, match="pandas Series"):
        WalkForwardResult(
            oos_returns=[0.01, 0.02],  # type: ignore[arg-type]
            fold_count=1,
            fold_starts=(),
            fold_ends=(),
            oos_sharpe=0.0,
            sharpe_ci_low=0.0,
            sharpe_ci_high=0.0,
            purge_days=0,
            embargo_days=0,
        )


def _valid_cpcv() -> CPCVResult:
    s = pd.Series([0.0, 0.1])
    return CPCVResult(
        paths=(s, s),
        n_groups=6,
        k_test=2,
        n_combinations=15,
        path_sharpes=(0.5, 0.7),
        median_path_sharpe=0.6,
    )


def test_cpcv_valid() -> None:
    assert _valid_cpcv().n_combinations == 15


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("n_groups", 0, "n_groups must be positive"),
        ("k_test", 6, "k_test must satisfy"),
        ("k_test", 0, "k_test must satisfy"),
        ("n_combinations", 0, "n_combinations must be positive"),
    ],
)
def test_cpcv_rejects(field: str, value: object, match: str) -> None:
    s = pd.Series([0.0])
    kwargs = dict(
        paths=(s,),
        n_groups=6,
        k_test=2,
        n_combinations=15,
        path_sharpes=(0.5,),
        median_path_sharpe=0.6,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        CPCVResult(**kwargs)  # type: ignore[arg-type]


def test_cpcv_rejects_sharpe_length_mismatch() -> None:
    s = pd.Series([0.0])
    with pytest.raises(ValueError, match="path_sharpes length"):
        CPCVResult(
            paths=(s, s),
            n_groups=6,
            k_test=2,
            n_combinations=15,
            path_sharpes=(0.5,),
            median_path_sharpe=0.5,
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("psr_of_threshold", 1.1, "psr_of_threshold"),
        ("dsr", -0.1, "dsr must lie"),
        ("p_value", 2.0, "p_value must lie"),
        ("n_trials_effective", 0.5, "n_trials_effective"),
        ("sample_size", 0, "sample_size must be positive"),
    ],
)
def test_dsr_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        realized_sr=1.0,
        deflated_threshold=0.4,
        psr_of_threshold=0.8,
        dsr=0.6,
        p_value=0.05,
        n_trials_effective=10.0,
        sample_size=500,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        DSRResult(**kwargs)  # type: ignore[arg-type]


def test_dsr_valid() -> None:
    res = DSRResult(
        realized_sr=1.0,
        deflated_threshold=0.4,
        psr_of_threshold=0.8,
        dsr=0.6,
        p_value=0.05,
        n_trials_effective=10.0,
        sample_size=500,
    )
    assert res.dsr == 0.6


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("pbo", 1.5, "pbo must lie"),
        ("n_splits", 0, "n_splits must be positive"),
        ("s_partitions", 5, "even integer"),
        ("s_partitions", 0, "even integer"),
    ],
)
def test_pbo_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(pbo=0.3, logit_lambdas=(0.1, -0.2), n_splits=4, s_partitions=16)
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        PBOResult(**kwargs)  # type: ignore[arg-type]


def test_pbo_valid() -> None:
    assert PBOResult(pbo=0.3, logit_lambdas=(0.1,), n_splits=4, s_partitions=16).pbo == 0.3


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("p_value", 1.5, "p_value must lie"),
        ("n_obs", 0, "n_obs must be positive"),
        ("correlation", 1.5, "correlation must lie"),
        ("correlation", -1.5, "correlation must lie"),
    ],
)
def test_memmel_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(sr_a=1.0, sr_b=0.8, z_stat=1.2, p_value=0.2, n_obs=250, correlation=0.5)
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        MemmelResult(**kwargs)  # type: ignore[arg-type]


def test_memmel_valid() -> None:
    res = MemmelResult(sr_a=1.0, sr_b=0.8, z_stat=1.2, p_value=0.2, n_obs=250, correlation=0.5)
    assert res.n_obs == 250


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("alpha", 0.0, "alpha must lie"),
        ("alpha", 1.0, "alpha must lie"),
        ("n_boot", 0, "n_boot must be positive"),
        ("expected_block", 0, "expected_block must be positive"),
    ],
)
def test_bootstrap_ci_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        point_estimate=0.5, ci_low=0.1, ci_high=0.9, alpha=0.05, n_boot=1000, expected_block=5
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        BootstrapCI(**kwargs)  # type: ignore[arg-type]


def test_bootstrap_ci_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="ci_low must be"):
        BootstrapCI(
            point_estimate=0.5, ci_low=0.9, ci_high=0.1, alpha=0.05, n_boot=10, expected_block=5
        )


def _valid_spa() -> SPAResult:
    return SPAResult(
        p_value_consistent=0.1,
        p_value_lower=0.05,
        p_value_upper=0.2,
        best_model="m3",
        n_models=8,
        n_boot=1000,
    )


def test_spa_valid() -> None:
    assert _valid_spa().best_model == "m3"


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("p_value_consistent", 1.5, "p_value_consistent"),
        ("p_value_lower", -0.1, "p_value_lower"),
        ("p_value_upper", 2.0, "p_value_upper"),
        ("n_models", 0, "n_models must be positive"),
        ("n_boot", 0, "n_boot must be positive"),
    ],
)
def test_spa_rejects(field: str, value: object, match: str) -> None:
    kwargs = dict(
        p_value_consistent=0.1,
        p_value_lower=0.05,
        p_value_upper=0.2,
        best_model="m3",
        n_models=8,
        n_boot=1000,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        SPAResult(**kwargs)  # type: ignore[arg-type]


def _valid_report() -> ProtocolReport:
    return ProtocolReport(
        walk_forward=_valid_walk_forward(),
        cpcv=_valid_cpcv(),
        dsr=DSRResult(
            realized_sr=1.0,
            deflated_threshold=0.4,
            psr_of_threshold=0.8,
            dsr=0.6,
            p_value=0.05,
            n_trials_effective=10.0,
            sample_size=500,
        ),
        pbo=None,
        memmel=None,
        spa=_valid_spa(),
        hac_se=0.02,
        is_oos_decay_pct=12.5,
        broken_pair_count=0,
        spec_hash="abc123",
        trial_id=1,
        seed=7,
    )


def test_protocol_report_valid() -> None:
    rep = _valid_report()
    assert rep.spec_hash == "abc123"
    assert rep.metadata == {}


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("broken_pair_count", -1, "broken_pair_count"),
        ("trial_id", -1, "trial_id"),
        ("spec_hash", "", "spec_hash"),
    ],
)
def test_protocol_report_rejects(field: str, value: object, match: str) -> None:
    base = dict(
        walk_forward=_valid_walk_forward(),
        cpcv=_valid_cpcv(),
        dsr=DSRResult(
            realized_sr=1.0,
            deflated_threshold=0.4,
            psr_of_threshold=0.8,
            dsr=0.6,
            p_value=0.05,
            n_trials_effective=10.0,
            sample_size=500,
        ),
        pbo=None,
        memmel=None,
        spa=None,
        hac_se=0.02,
        is_oos_decay_pct=12.5,
        broken_pair_count=0,
        spec_hash="abc123",
        trial_id=1,
        seed=7,
    )
    base[field] = value
    with pytest.raises(ValueError, match=match):
        ProtocolReport(**base)  # type: ignore[arg-type]
