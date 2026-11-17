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
  4. residual_boot - defaults to True (as in R) and is ignored for naive SEs;
                    the residual bootstrap runs and reports Dropped_n.
  5. weights      - scale_weight rescales for every var_est and sets the HC0
                    labels; the caller's DataFrame is never mutated.

Run with:  python test_regression.py
"""

import pandas as pd
from RDSTools import RDSdata, RDSglm, RDSlm, load_toy_data

# Small resample count: these tests check behaviour, not precision.
BOOT_N = 10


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
        lambda: RDSlm("Sex ~ Age", data=rds),
        "RDSglm",
        "RDSlm with binary outcome"
    )

    print("[OK] test_rdslm_rejects_binary_outcome")
    print("     message: %s" % msg)


def test_rdsglm_rejects_continuous_outcome():
    """RDSglm must refuse a continuous outcome and point at RDSlm."""
    rds = _toy_rds()

    msg = _assert_raises(
        lambda: RDSglm("Age ~ Sex", data=rds),
        "RDSlm",
        "RDSglm with continuous outcome"
    )

    print("[OK] test_rdsglm_rejects_continuous_outcome")
    print("     message: %s" % msg)


def test_each_function_accepts_its_own_outcome():
    """The happy path: each function runs on the outcome type it owns."""
    rds = _toy_rds()

    linear = RDSlm("Age ~ Sex", data=rds)
    logistic = RDSglm("Sex ~ Age", data=rds)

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

    result = RDSglm("Sex ~ Age", data=rds)
    text = str(result)

    assert "log-odds of M vs. reference F" in text, \
        "Expected the log-odds direction line in the output, got:\n%s" % text

    print("[OK] test_logistic_outcome_direction")
    print("     output states: log-odds of M vs. reference F")


def test_logistic_does_not_mutate_input():
    """Recoding the outcome must not alter the caller's DataFrame."""
    rds = _toy_rds()
    before = rds["Sex"].copy()

    RDSglm("Sex ~ Age", data=rds)

    assert rds["Sex"].equals(before), \
        "RDSglm modified the caller's Sex column"

    print("[OK] test_logistic_does_not_mutate_input")


def test_numeric_01_outcome_is_respected():
    """An outcome already coded 0/1 is left as the user coded it."""
    rds = _toy_rds()
    # Code M as the success explicitly; this should match the automatic coding.
    rds = rds.copy()
    rds["SexBinary"] = (rds["Sex"] == "M").astype(int)

    auto = RDSglm("Sex ~ Age", data=rds)
    manual = RDSglm("SexBinary ~ Age", data=rds)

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
        result = RDSlm("Age ~ Sex", data=rds,
                       var_est=method, boot_n=BOOT_N)
        assert result is not None, "%s returned nothing" % method
        print("[OK] var_est=%r accepted" % method)

    print("[OK] test_unsuffixed_var_est_is_accepted")


def test_suffixed_var_est_is_rejected():
    """Invalid var_est values (e.g. the old suffixed 'chain1') are rejected."""
    rds = _toy_rds()

    # Any var_est other than None, 'naive' or a bootstrap method is rejected up front.
    for fn, formula in ((RDSlm, "Age ~ Sex"), (RDSglm, "Sex ~ Age")):
        for bad in ("chain1", "bogus"):
            _assert_raises(
                lambda: fn(formula, data=rds, var_est=bad),
                "Please specify one of the variance estimation methods",
                "%s with var_est=%r" % (fn.__name__, bad)
            )

    print("[OK] test_suffixed_var_est_is_rejected")


def test_boot_n_requires_bootstrap():
    """boot_n is only meaningful with a bootstrap var_est."""
    rds = _toy_rds()

    _assert_raises(
        lambda: RDSlm("Age ~ Sex", data=rds,
                      var_est="naive", boot_n=BOOT_N),
        "boot_n",
        "boot_n with naive"
    )

    print("[OK] test_boot_n_requires_bootstrap")


# ---------------------------------------------------------------- 4. residual_boot

def test_residual_boot_ignored_for_naive():
    """residual_boot is ignored for naive SEs (as in R): explicit True or False
    gives the same naive result as leaving it unset, with no error."""
    rds = _toy_rds()

    for fn, formula, label in ((RDSlm, "Age ~ Sex", "RDSlm"),
                               (RDSglm, "Sex ~ Age", "RDSglm")):
        base = fn(formula, data=rds).coefficients
        for value in (True, False):
            for kw in ({}, {"var_est": "naive"}):
                res = fn(formula, data=rds, residual_boot=value, **kw).coefficients
                assert res.equals(base), \
                    "%s naive result changed with residual_boot=%r %r" % (label, value, kw)
                assert "Bootstrap Type" not in str(fn(formula, data=rds,
                                                      residual_boot=value, **kw)), \
                    "%s naive output should not report a bootstrap type" % label

        print("[OK] %s ignores residual_boot for naive" % label)

    print("[OK] test_residual_boot_ignored_for_naive")


def test_residual_boot_defaults_to_true():
    """Like R, residual_boot defaults to True, so a bootstrap var_est gives the
    residual bootstrap, and a plain naive call still works."""
    rds = _toy_rds()

    for fn, formula, label in ((RDSlm, "Age ~ Sex", "RDSlm"),
                               (RDSglm, "Sex ~ Age", "RDSglm")):
        boot = fn(formula, data=rds, var_est="chain", boot_n=BOOT_N)
        assert "Bootstrap Type  Residual" in str(boot), \
            "%s with var_est='chain' should default to the Residual bootstrap:\n%s" \
            % (label, boot)

        naive = fn(formula, data=rds)
        assert naive is not None, "%s naive call returned nothing" % label

        print("[OK] %s defaults to residual bootstrap; naive call unaffected" % label)

    print("[OK] test_residual_boot_defaults_to_true")


def test_residual_boot_runs_and_reports_dropped():
    """The residual bootstrap runs and reports its iteration accounting."""
    rds = _toy_rds()

    for fn, formula, label in ((RDSlm, "Age ~ Sex", "RDSlm"),
                               (RDSglm, "Sex ~ Age", "RDSglm")):
        result = fn(formula, data=rds, var_est="chain",
                    boot_n=BOOT_N, residual_boot=True)
        text = str(result)

        assert "Dropped_n" in text, \
            "%s residual bootstrap output is missing Dropped_n:\n%s" % (label, text)
        # Exact line: linear output also contains "Residual standard error",
        # so match the bootstrap-type line itself.
        assert "Bootstrap Type  Residual" in text, \
            "%s should report the Residual bootstrap type:\n%s" % (label, text)

        print("[OK] %s residual bootstrap ran" % label)

    print("[OK] test_residual_boot_runs_and_reports_dropped")


def test_bootstrap_reports_iteration_counts():
    """A case (network) bootstrap (residual_boot=False) reports its iteration count."""
    rds = _toy_rds()

    result = RDSlm("Age ~ Sex", data=rds,
                   var_est="chain", boot_n=BOOT_N, residual_boot=False)
    text = str(result)

    assert "Bootstrap Type  Case" in text, \
        "residual_boot=False should run the Case bootstrap:\n%s" % text
    assert "Iteration_n" in text, "Output should report Iteration_n:\n%s" % text
    assert "Dropped_n" in text, "Output should report Dropped_n:\n%s" % text

    print("[OK] test_bootstrap_reports_iteration_counts")


# ------------------------------------------------------- 5. weights / scaling

def test_hc0_labels_follow_scale_weight():
    """Weighted naive fits always use HC0 SEs (as in R); scale_weight only
    controls the 'Naive (HC0)' / 'Robust (HC0) Wald F-statistic' labels."""
    rds = _toy_rds()

    lm_on = RDSlm("Age ~ Sex", data=rds, weight="WEIGHT", scale_weight=True)
    lm_off = RDSlm("Age ~ Sex", data=rds, weight="WEIGHT", scale_weight=False)
    assert "Naive (HC0)" in str(lm_on), "Expected 'Naive (HC0)' label:\n%s" % lm_on
    assert "Robust (HC0) Wald F-statistic:" in str(lm_on), \
        "Expected robust F label:\n%s" % lm_on
    assert "Naive (HC0)" not in str(lm_off) and "Robust (HC0)" not in str(lm_off), \
        "scale_weight=False should not use the HC0 labels:\n%s" % lm_off

    # The robust fit must keep t-values and p-values (t distribution, as in R's
    # pt(..., df = df.residual)); they were once dropped because statsmodels
    # labels HC0 results z / P>|z| unless use_t=True.
    for col in ("Estimate", "Std.Error", "t_values", "p_values"):
        assert col in lm_on.coefficients.columns, \
            "Weighted naive RDSlm is missing %r: %s" % (col, list(lm_on.coefficients.columns))
        assert col in str(lm_on), "Printed output is missing %r:\n%s" % (col, lm_on)

    # Same HC0 SEs either way: rescaling by a constant does not change them.
    se_on = lm_on.coefficients["Std.Error"].to_numpy()
    se_off = lm_off.coefficients["Std.Error"].to_numpy()
    assert all(abs(a - b) < 1e-6 for a, b in zip(se_on, se_off)), \
        "HC0 SEs should not depend on scale_weight: %r vs %r" % (se_on, se_off)

    glm_on = RDSglm("Sex ~ Age", data=rds, weight="WEIGHT", scale_weight=True)
    assert "Naive (HC0)" in str(glm_on), "Expected 'Naive (HC0)' label:\n%s" % glm_on

    print("[OK] test_hc0_labels_follow_scale_weight")


def test_weight_scaling_does_not_mutate_input():
    """Weights are rescaled for naive and bootstrap fits without touching the
    caller's DataFrame."""
    rds = _toy_rds()
    before = rds["WEIGHT"].copy()

    RDSlm("Age ~ Sex", data=rds, weight="WEIGHT")
    RDSlm("Age ~ Sex", data=rds, weight="WEIGHT", var_est="chain", boot_n=BOOT_N)
    RDSglm("Sex ~ Age", data=rds, weight="WEIGHT", var_est="chain", boot_n=BOOT_N)

    assert rds["WEIGHT"].equals(before), "Weight scaling modified the caller's WEIGHT column"

    print("[OK] test_weight_scaling_does_not_mutate_input")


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
        test_boot_n_requires_bootstrap,
        test_residual_boot_ignored_for_naive,
        test_residual_boot_defaults_to_true,
        test_residual_boot_runs_and_reports_dropped,
        test_bootstrap_reports_iteration_counts,
        test_hc0_labels_follow_scale_weight,
        test_weight_scaling_does_not_mutate_input,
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