"""
Tests for RDSTools regression functionality (RDSlm and RDSglm).

Covers the behaviour that changed when regression was split into RDSlm (linear)
and RDSglm (logistic):

  1. Routing      - each function accepts only its own outcome type and points
                    the user to the other one otherwise.
  2. Outcome coding - a two-level response is coded alphabetically
                    (first level = 0 / baseline, second = 1 / success), and the
                    modelled direction is stated in the output.
  3. var_est names - the bootstrap methods are called WITHOUT the numeric
                    suffix ('chain', not 'chain1').
  4. res_boot     - the residual bootstrap runs and reports n_Dropped.

Run with:  python test_regression.py
"""

import pandas as pd
from RDSTools import RDSdata, RDSglm, RDSlm, load_toy_data

# Small resample count: these tests check behaviour, not precision.
RESAMPLE_N = 10


def _toy_rds():
    """Load and process the built-in toy dataset into RDS format."""
    return RDSdata(
        data=load_toy_data(),
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
        zero_degree="mean",
        NA_degree="mean"
    )


def _assert_raises(fn, needle, label):
    """Assert fn() raises ValueError whose message contains needle."""
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), \
            "%s: expected %r in message, got: %s" % (label, needle, e)
        return str(e)
    raise AssertionError("%s: expected a ValueError, none was raised" % label)


# ---------------------------------------------------------------- 1. routing

def test_rdslm_rejects_binary_outcome():
    """RDSlm must refuse a binary outcome and point at RDSglm."""
    rds = _toy_rds()

    msg = _assert_raises(
        lambda: RDSlm(data=rds, formula="Sex ~ Age"),
        "RDSglm",
        "RDSlm with binary outcome"
    )

    print("[OK] test_rdslm_rejects_binary_outcome")
    print("     message: %s" % msg)


def test_rdsglm_rejects_continuous_outcome():
    """RDSglm must refuse a continuous outcome and point at RDSlm."""
    rds = _toy_rds()

    msg = _assert_raises(
        lambda: RDSglm(data=rds, formula="Age ~ Sex"),
        "RDSlm",
        "RDSglm with continuous outcome"
    )

    print("[OK] test_rdsglm_rejects_continuous_outcome")
    print("     message: %s" % msg)


def test_each_function_accepts_its_own_outcome():
    """The happy path: each function runs on the outcome type it owns."""
    rds = _toy_rds()

    linear = RDSlm(data=rds, formula="Age ~ Sex")
    logistic = RDSglm(data=rds, formula="Sex ~ Age")

    # Linear reports t-values, logistic reports z-values.
    assert "t_values" in linear.coefficients.columns, \
        "RDSlm should report t_values, got: %s" % list(linear.coefficients.columns)
    assert "z value" in logistic.coefficients.columns, \
        "RDSglm should report z values, got: %s" % list(logistic.coefficients.columns)

    # Both should estimate an intercept plus one slope.
    assert len(linear.coefficients) == 2, \
        "Expected 2 linear coefficients, got %d" % len(linear.coefficients)
    assert len(logistic.coefficients) == 2, \
        "Expected 2 logistic coefficients, got %d" % len(logistic.coefficients)

    print("[OK] test_each_function_accepts_its_own_outcome")


# --------------------------------------------------------- 2. outcome coding

def test_logistic_outcome_direction():
    """Sex {F, M} must model M (alphabetically second) as the success."""
    rds = _toy_rds()

    result = RDSglm(data=rds, formula="Sex ~ Age")
    text = str(result)

    assert "log-odds of M vs. reference F" in text, \
        "Expected the log-odds direction line in the output, got:\n%s" % text

    print("[OK] test_logistic_outcome_direction")
    print("     output states: log-odds of M vs. reference F")


def test_logistic_does_not_mutate_input():
    """Recoding the outcome must not alter the caller's DataFrame."""
    rds = _toy_rds()
    before = rds["Sex"].copy()

    RDSglm(data=rds, formula="Sex ~ Age")

    assert rds["Sex"].equals(before), \
        "RDSglm modified the caller's Sex column"

    print("[OK] test_logistic_does_not_mutate_input")


def test_numeric_01_outcome_is_respected():
    """An outcome already coded 0/1 is left as the user coded it."""
    rds = _toy_rds()
    # Code M as the success explicitly; this should match the automatic coding.
    rds = rds.copy()
    rds["SexBinary"] = (rds["Sex"] == "M").astype(int)

    auto = RDSglm(data=rds, formula="Sex ~ Age")
    manual = RDSglm(data=rds, formula="SexBinary ~ Age")

    auto_est = auto.coefficients["Estimate"].to_numpy()
    manual_est = manual.coefficients["Estimate"].to_numpy()

    # Same model, so the coefficients should agree.
    for a, m in zip(auto_est, manual_est):
        assert abs(a - m) < 1e-6, \
            "Automatic coding (M=1) disagrees with manual 0/1 coding: %r vs %r" \
            % (auto_est, manual_est)

    print("[OK] test_numeric_01_outcome_is_respected")


# ------------------------------------------------------------ 3. var_est names

def test_unsuffixed_var_est_is_accepted():
    """The bootstrap methods are called without a numeric suffix."""
    rds = _toy_rds()

    for method in ("chain", "tree_uni", "tree_bi"):
        result = RDSlm(data=rds, formula="Age ~ Sex",
                       var_est=method, resample_n=RESAMPLE_N)
        assert result is not None, "%s returned nothing" % method
        print("[OK] var_est=%r accepted" % method)

    print("[OK] test_unsuffixed_var_est_is_accepted")


def test_suffixed_var_est_is_rejected():
    """The old suffixed names ('chain1') are no longer callable."""
    rds = _toy_rds()

    # Without resample_n the call falls through to the final var_est check.
    _assert_raises(
        lambda: RDSlm(data=rds, formula="Age ~ Sex", var_est="chain1"),
        "Invalid var_est",
        "old suffixed name 'chain1'"
    )

    print("[OK] test_suffixed_var_est_is_rejected")


def test_resample_n_requires_bootstrap():
    """resample_n is only meaningful with a bootstrap var_est."""
    rds = _toy_rds()

    _assert_raises(
        lambda: RDSlm(data=rds, formula="Age ~ Sex",
                      var_est="naive", resample_n=RESAMPLE_N),
        "resample_n",
        "resample_n with naive"
    )

    print("[OK] test_resample_n_requires_bootstrap")


# ---------------------------------------------------------------- 4. res_boot

def test_res_boot_requires_bootstrap_var_est():
    """res_boot=True is invalid without a bootstrap method."""
    rds = _toy_rds()

    _assert_raises(
        lambda: RDSlm(data=rds, formula="Age ~ Sex", res_boot=True),
        "res_boot",
        "res_boot without bootstrap var_est"
    )

    print("[OK] test_res_boot_requires_bootstrap_var_est")


def test_res_boot_runs_and_reports_dropped():
    """The residual bootstrap runs and reports its iteration accounting."""
    rds = _toy_rds()

    for fn, formula, label in ((RDSlm, "Age ~ Sex", "RDSlm"),
                               (RDSglm, "Sex ~ Age", "RDSglm")):
        result = fn(data=rds, formula=formula, var_est="chain",
                    resample_n=RESAMPLE_N, res_boot=True)
        text = str(result)

        assert "n_Dropped" in text, \
            "%s residual bootstrap output is missing n_Dropped:\n%s" % (label, text)
        # Exact line: linear output also contains "Residual standard error",
        # so match the bootstrap-type line itself.
        assert "Bootstrap Type  Residual" in text, \
            "%s should report the Residual bootstrap type:\n%s" % (label, text)

        print("[OK] %s residual bootstrap ran" % label)

    print("[OK] test_res_boot_runs_and_reports_dropped")


def test_bootstrap_reports_iteration_counts():
    """A case (network) bootstrap reports its iteration count."""
    rds = _toy_rds()

    result = RDSlm(data=rds, formula="Age ~ Sex",
                   var_est="chain", resample_n=RESAMPLE_N)
    text = str(result)

    assert "n_Iteration" in text, "Output should report n_Iteration:\n%s" % text
    assert "n_Dropped" in text, "Output should report n_Dropped:\n%s" % text

    print("[OK] test_bootstrap_reports_iteration_counts")


# -------------------------------------------------------------------- runner

def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("RUNNING REGRESSION TESTS")
    print("=" * 60 + "\n")

    tests = [
        test_rdslm_rejects_binary_outcome,
        test_rdsglm_rejects_continuous_outcome,
        test_each_function_accepts_its_own_outcome,
        test_logistic_outcome_direction,
        test_logistic_does_not_mutate_input,
        test_numeric_01_outcome_is_respected,
        test_unsuffixed_var_est_is_accepted,
        test_suffixed_var_est_is_rejected,
        test_resample_n_requires_bootstrap,
        test_res_boot_requires_bootstrap_var_est,
        test_res_boot_runs_and_reports_dropped,
        test_bootstrap_reports_iteration_counts,
    ]

    try:
        for test in tests:
            test()
            print()

        print("=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)

    except AssertionError as e:
        print("\nTEST FAILED: %s" % e)
        raise
    except Exception as e:
        print("\nERROR: %s" % e)
        raise


if __name__ == '__main__':
    run_all_tests()