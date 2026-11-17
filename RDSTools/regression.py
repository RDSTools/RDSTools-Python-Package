import pandas as pd
import numpy as np
import warnings
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from .bootstrap import RDSboot
from .parallel_bootstrap import RDSBootOptimizedParallel
from scipy import stats
from scipy.special import expit


def _formula_all_vars(formula, data):
    """Bare variable names referenced by a formula that are columns of `data`.

    Python analogue of R's all.vars(formula): for 'M1_PURCHASE ~ C(sex) + AGE'
    it returns ['AGE', 'M1_PURCHASE', 'sex'] -- the underlying columns, with any
    C()/transformation wrappers stripped. Used to drop rows that are incomplete on
    the model variables before fitting, exactly as R's
    group[complete.cases(group[, all.vars(formula)]), ] does.
    """
    import ast
    desc = patsy.ModelDesc.from_formula(formula)
    cols = set()
    for termlist in (desc.lhs_termlist, desc.rhs_termlist):
        for term in termlist:
            for factor in term.factors:
                code = getattr(factor, "code", None) or factor.name()
                try:
                    tree = ast.parse(code, mode="eval")
                    found = [n.id for n in ast.walk(tree)
                             if isinstance(n, ast.Name) and n.id in data.columns]
                    if found:
                        cols.update(found)
                    elif code in data.columns:
                        cols.add(code)
                except SyntaxError:
                    if code in data.columns:
                        cols.add(code)
    return sorted(cols)


class RDSRegressionResult:
    """Custom class that displays RDS regression results in a formatted way"""

    def __init__(self, coefficients, r_squared, f_statistic, formula, n_original,
                 n_analysis=None, is_weighted=False, var_est_method='naive', bootstrap_estimates=None,
                 node_counts=None, n_iterations=None, residual_std_error=None, results_object=None,
                 df_resid=None, logistic_info=None, residual_bootstrap=False, robust_hc0=False):

        # Store calculated values as attributes
        self.coefficients = coefficients
        self.r_squared = r_squared
        self.f_statistic = f_statistic
        self.formula = formula
        self.n_original = n_original
        self.n_analysis = n_analysis if n_analysis is not None else n_original
        self.is_weighted = is_weighted
        self.var_est_method = var_est_method
        self.bootstrap_estimates = bootstrap_estimates or []
        self.node_counts = node_counts or []
        self.n_iterations = n_iterations
        self.residual_std_error = residual_std_error
        self.results_object = results_object
        self.df_resid = df_resid
        self.logistic_info = logistic_info
        self.residual_bootstrap = residual_bootstrap
        # HC0 labels: naive + weighted + scale_weight=True (as in R)
        self.robust_hc0 = robust_hc0

        # Calculate node statistics if bootstrap data exists
        if node_counts:
            self.mean_nodes = round(np.mean(node_counts), 1)
            self.min_nodes = int(np.min(node_counts))
            self.q1_nodes = int(np.percentile(node_counts, 25))
            self.median_nodes = int(np.median(node_counts))
            self.q3_nodes = int(np.percentile(node_counts, 75))
            self.max_nodes = int(np.max(node_counts))
        else:
            self.mean_nodes = None
            self.min_nodes = None
            self.q1_nodes = None
            self.median_nodes = None
            self.q3_nodes = None
            self.max_nodes = None

    def __repr__(self):
        return self._format_output()

    def __str__(self):
        return self._format_output()

    def _format_output(self):
        lines = []

        # Add formula
        lines.append("Call:")
        lines.append(f"{self.formula}")
        lines.append("--------------------------------------------------------")

        # Format coefficients
        lines.append("Coefficients:")

        # Make a copy of the coefficients and filter out confidence interval columns
        coef_df = self.coefficients.copy()

        # Filter out confidence interval columns
        cols_to_keep = []
        for col in coef_df.columns:
            # Skip any column that has brackets (like [0.025, 0.975])
            if isinstance(col, str) and ('[' in col or ']' in col or 'conf' in col.lower()):
                continue
            # Skip tuple columns which are often used for confidence intervals
            if isinstance(col, tuple):
                continue
            cols_to_keep.append(col)

        # Keep only standard columns - UPDATED to include 'z value'
        standard_cols = ['Estimate', 'Std.Error', 't_values', 'p_values', 'z value']
        cols_to_keep = [col for col in cols_to_keep if col in standard_cols]

        if cols_to_keep:
            coef_df = coef_df[cols_to_keep]

        coef_str = coef_df.to_string(float_format=lambda x: f"{x:.4f}")
        lines.append(coef_str)
        lines.append("")

        # Different output for linear vs logistic regression
        if self.residual_std_error is not None:  # Linear regression
            # Add significance codes
            lines.append("")
            lines.append(
                f"Residual standard error: {self.residual_std_error:.4f} on {self.df_resid:.2f} degrees of freedom")

            # Format R-squared for linear regression
            r_sq = self.r_squared
            lines.append(f"Multiple R-squared:  {r_sq[0]:.4f}, Adjusted R-squared:  {r_sq[1]:.4f}")

            # Format F-statistic for linear regression
            f_stat = self.f_statistic
            if not np.isnan(f_stat[0]):
                f_pvalue = 1 - stats.f.cdf(f_stat[0], f_stat[1], f_stat[2])
                f_label = "Robust (HC0) Wald F-statistic:" if self.robust_hc0 else "F-statistic:"
                lines.append(f"{f_label} {f_stat[0]:.4f} with p-value: {f_pvalue:.4f}")

        else:  # Logistic regression
            # Add deviance information for logistic regression
            if self.logistic_info is not None:
                null_deviance = self.logistic_info.get('null_deviance', 0)
                residual_deviance = self.logistic_info.get('residual_deviance', 0)
                df_null = self.logistic_info.get('df_null', 0)
                df_resid = self.logistic_info.get('df_resid', 0)
                aic = self.logistic_info.get('aic', 0)

                # Name the modeled quantity in standard logistic terms: the
                # coefficients are on the log-odds scale for the success level
                # relative to the baseline (reference) level.
                success_label = self.logistic_info.get('success_label')
                baseline_label = self.logistic_info.get('baseline_label')
                if success_label is not None and baseline_label is not None:
                    lines.append(
                        f"Coefficients: log-odds of {success_label} vs. reference {baseline_label}")

                lines.append(f"    Null deviance: {null_deviance:.1f}  on {df_null:.4f}  degrees of freedom")
                lines.append(f"Residual deviance: {residual_deviance:.1f}  on {df_resid:.4f}  degrees of freedom")
                lines.append(f"AIC: {aic:.1f}")

        lines.append("--------------------------------------------------------")
        lines.append("")

        # Determine weight text
        weight_text = "Weighted" if self.is_weighted else "Not weighted"

        # Basic output (similar to mean.py format)
        lines.append(f"Data_n                  {self.n_original}")
        lines.append(f"Analysis_n              {round(self.n_analysis)}")
        lines.append(f"Weight                  {weight_text}")
        se_label = "Naive (HC0)" if self.robust_hc0 else self.var_est_method
        lines.append(f"SE Method               {se_label}")

        # Bootstrap summary if available
        if self.n_iterations is not None and self.node_counts:
            lines.append("")
            lines.append("— Resample Summary —")
            lines.append(f"Bootstrap Type  {'Residual' if self.residual_bootstrap else 'Case'}")
            lines.append(f"Iteration_n     {self.n_iterations}")
            n_dropped = self.n_iterations - len(self.node_counts)
            lines.append(f"Dropped_n       {n_dropped}")
            lines.append("Resample_n      Mean    SD")

            node_sd = round(np.std(self.node_counts), 2) if self.node_counts else 'NA'
            lines.append(f"                {self.mean_nodes:.1f}   {node_sd}")
            lines.append("                Min     1Q      Med     3Q      Max")
            lines.append(
                f"                 {self.min_nodes}     {self.q1_nodes}     {self.median_nodes}     {self.q3_nodes}     {self.max_nodes}")

        return "\n".join(lines)


def _prepare_binary_outcome(y_ser):
    """Recode a two-level logistic response to an explicit 0/1 column.

    Motivation
    ----------
    When the response is a string / categorical, patsy builds a TWO-column
    response matrix ordered alphabetically (e.g. [Sex[F], Sex[M]]). statsmodels'
    Binomial family then reads column 0 as the "success", which makes the
    alphabetically FIRST level the modeled event. That is the opposite of the
    convention patsy uses for predictors (where the alphabetically first level is
    the dropped baseline), so the two sides of the same formula disagree and the
    reported direction is easy to misread.

    To keep one predictable convention, a two-level response is recoded here to a
    single 0/1 column: the alphabetically FIRST level becomes 0 (baseline) and the
    second becomes 1 (success). This matches the predictor-side "first level is
    baseline" rule. A response the user already supplied as numeric 0/1 is left
    untouched (their explicit coding is respected).

    Returns
    -------
    (mapped, success_label, baseline_label)
        mapped : pandas.Series or None
            The recoded 0/1 column, or None when no recoding is needed/possible
            (already 0/1, or not a clean two-level response).
        success_label, baseline_label : str or None
            The levels mapped to 1 and 0 respectively (None when not applicable).
    """
    non_null = y_ser.dropna()
    levels_raw = pd.unique(non_null)

    # Only a clean two-level response is recoded; anything else is left to the
    # existing downstream handling unchanged.
    if len(levels_raw) != 2:
        return None, None, None

    # Boolean: False -> 0 (baseline), True -> 1 (success).
    if pd.api.types.is_bool_dtype(y_ser):
        return y_ser.astype('float'), 'True', 'False'

    if pd.api.types.is_numeric_dtype(y_ser):
        num_levels = set(float(v) for v in levels_raw)
        # Already explicit 0/1 -> respect the user's coding, do not touch.
        if num_levels <= {0.0, 1.0}:
            return None, '1', '0'
        # Two numeric levels that are not 0/1 -> smaller is baseline, larger success.
        baseline, success = sorted(levels_raw)
        mapped = y_ser.map({baseline: 0.0, success: 1.0}).astype('float')
        return mapped, str(success), str(baseline)

    # Strings / object / categorical -> alphabetical: first = baseline, second = success.
    baseline, success = sorted(str(v) for v in levels_raw)
    mapped = y_ser.astype('string').map({baseline: 0.0, success: 1.0}).astype('float')
    return mapped, success, baseline



def _report_dropped_resamples(failures, n_requested, n_kept):
    """Emit ONE summary line for resample iterations that were discarded.

    Previously each failed iteration printed its own traceback message, so a normal
    run on data with sparse levels produced dozens of 'Error in bootstrap sample N'
    lines and looked broken -- even though discarding those iterations is the intended
    behaviour and the count is already reported as Dropped_n.

    Parameters
    ----------
    failures : dict
        Mapping of error message -> number of iterations that failed with it. Iterations
        skipped by the separation / perfect-fit filters are not errors and so are not in
        here; they are still reflected in the n_requested - n_kept total.
    n_requested : int
        Number of iterations requested (boot_n).
    n_kept : int
        Number of iterations retained and used for the standard errors.
    """
    n_dropped = n_requested - n_kept
    if n_dropped <= 0:
        return

    msg = (f"{n_dropped} of {n_requested} resamples were dropped and excluded from the "
           f"standard errors ({n_kept} retained).")

    if failures:
        # Show the distinct failure reasons, most frequent first, so a systematic
        # problem is visible without one line per iteration.
        reasons = sorted(failures.items(), key=lambda kv: kv[1], reverse=True)
        detail = "; ".join(f"{count} x {reason}" for reason, count in reasons)
        msg += f" Fit errors: {detail}."

    n_filtered = n_dropped - sum(failures.values())
    if n_filtered > 0:
        msg += (f" The remaining {n_filtered} were skipped as degenerate "
                f"(perfect fit / separation).")

    if n_dropped / n_requested > 0.1:
        msg += (" This is a high drop rate; a sparse factor level or a very small "
                "resample size is the usual cause.")

    warnings.warn(msg, RuntimeWarning, stacklevel=2)


def RDSlm(formula, data, weight=None, scale_weight=True, var_est=None, boot_n=None, n_cores=None,
                  return_bootstrap_estimates=False, return_node_counts=False, residual_boot=True):
    """
    Linear Regression Modeling with Respondent Driven Sampling (RDS) Sample Data

    This function mimics the lm function in R stats package with capabilities to handle RDS
    data in linear model estimation. Standard errors of regression coefficients are
    calculated using naive or resampling approaches from 'RDSboot'.

    The dependent variable must be numeric (continuous). For a binary / character / factor
    outcome (logistic regression), use RDSglm instead — this function raises a ValueError in
    that case, mirroring the lm / glm split in R.

    Parameters:
    -----------
    formula : str
        Description of the model with dependent and independent variables. (e.g., "y ~ x1 + x2")
        The dependent variable must be numeric; a character/factor (binary) response raises a
        ValueError directing you to RDSglm.
    data : pandas.DataFrame
        The output DataFrame from RDSdata
    weight : str, optional
        Name of the weight variable.
        User specified weight variable for a weighted analysis.
        When set to None, the function performs an unweighted analysis.
    scale_weight : bool, optional
        If True (the default) and weight is given, the weights are rescaled so that
        they sum to the sample size. Ignored when weight is None. When weights are
        used with var_est='naive', standard errors of the regression coefficients come
        from the sandwich estimator (HC0); with a bootstrap var_est, standard errors
        are computed from the bootstrapped estimates of the regression coefficients.
    var_est : str, optional
        One of the bootstrap types or the delta (naive) method.
        By default, the function calculates naive standard errors.
        Variance estimation options include 'naive' or bootstrap methods: 'chain', 'tree_uni', 'tree_bi'
    boot_n : int, optional
        Specifies the number of resample iterations.
        Note that this argument is None when var_est = 'naive'.
        Required for bootstrap methods, default 300
    n_cores : int, optional
        Number of CPU cores to use for parallel bootstrap processing.
        If specified, uses optimized parallel bootstrap. If None, uses
        standard sequential bootstrap.
    return_bootstrap_estimates : bool, optional
        If True, return bootstrap coefficient estimates along with main results (only for bootstrap methods)
    return_node_counts : bool, optional
        If True, return sample size per iteration along with main results (only for bootstrap methods)
    residual_boot : bool, optional
        If True (the default), use a residual bootstrap; set to False to use the case
        (network) bootstrap instead. Only applies when var_est is a bootstrap method;
        ignored for naive standard errors. The reported coefficient estimates are the
        original (complete-case) fit betas and the standard errors are the standard deviation of
        the per-iteration betas (ddof=1), aggregated exactly as the case bootstrap does.

        Residual bootstrap:
          1. Fit the model once on the original (complete-case) data to obtain the
             coefficients (betas) and residuals.
          2. Network-bootstrap the original data. For each iteration, keep the complete
             cases among the drawn IDs and match each drawn row to its original residual
             by ID.
          3. For each iteration, form y* = X.beta_hat + e using the original betas, where
             e is the residual matched by ID, then refit to obtain that iteration's betas.
             (Because the residual is matched back to its own ID, y* reconstructs the
             observed response for that row; this y* step is retained deliberately even
             though it is redundant in this configuration.)
          Iterations whose refit is a degenerate perfect fit are dropped (filtering step).

        Dropped iterations are excluded from the standard errors, the model-fit
        statistics, and the resample summary, and are counted in Dropped_n.

    Returns:
    --------
    RDSRegressionResult or tuple
        An RDSRegressionResult object. Printing it (print(out)) renders the formatted
        summary; the underlying values are available as the attributes below.

        Note for R users: this object is NOT the named list returned by RDSlm() in R.
        There are no .model_fit, .additional_info, .resample_summary or
        .resample_estimates attributes -- those are sections of the printed output,
        backed by the attributes listed here.

        Model and coefficients
            formula : str
                The model formula used for the estimation.
            coefficients : pandas.DataFrame
                Point estimates, standard errors, t-values, and p-values for each
                coefficient, in columns 'Estimate', 'Std.Error', 't_values', 'p_values'.
            results_object : statsmodels results or None
                The fitted statsmodels object for the point estimates. None for
                var_est='naive'.

        Model fit (the "model_fit" section of the printed output)
            r_squared : list of float
                [R-squared, adjusted R-squared]. Under a bootstrap var_est these are the
                means over the retained iterations, not the original-fit values.
            f_statistic : list of float
                [F, df_model, df_resid]. F is likewise the mean over retained iterations
                under a bootstrap var_est.
            residual_std_error : float
                Residual standard error (mean over retained iterations under a bootstrap
                var_est). Always None for logistic fits, which is how the printer
                distinguishes the linear and logistic layouts.
            df_resid : float
                Residual degrees of freedom; the mean over retained iterations under a
                bootstrap var_est. This is also the df used for the bootstrap p-values.
            logistic_info : None
                Always None for RDSlm; populated only by RDSglm.

        Estimation settings (the "additional_info" section of the printed output)
            var_est_method : str
                Variance estimation method ('Naive' when var_est is None).
            is_weighted : bool
                Whether a weighted analysis was used.
            n_original : int
                Total number of observations in the input data (printed as Data_n).
            n_analysis : int
                Number of observations used in the analysis, after NA removal across all
                formula terms (printed as Analysis_n).
            n_iterations : int or None
                Number of resampling iterations REQUESTED (i.e. boot_n). None for
                var_est='naive'.
            residual_bootstrap : bool
                Whether the residual bootstrap was used instead of the case bootstrap.

        Resampling (the "resample_summary" section of the printed output)
            bootstrap_estimates : list of pandas.Series
                Coefficient estimates for each RETAINED resampling iteration. Empty for
                var_est='naive'. This is the per-iteration coefficient table; it is
                returned separately when return_bootstrap_estimates=True.
            node_counts : list of int
                Resample size for each retained iteration. Empty for var_est='naive'.
                Returned separately when return_node_counts=True.
            mean_nodes, min_nodes, q1_nodes, median_nodes, q3_nodes, max_nodes
                Descriptive summary of node_counts. All None for var_est='naive'.

        There is no Dropped_n attribute: the printed value is derived as
        n_iterations - len(node_counts), i.e. the number of requested iterations that were
        discarded (fit failure, or the degenerate perfect-fit filter under residual_boot).
        Dropped iterations are excluded from the standard errors, the averaged model-fit
        statistics, and the resample summary.

        When return_bootstrap_estimates=False and return_node_counts=False (default):
            Returns RDSRegressionResult object only

        When return_bootstrap_estimates=True and return_node_counts=False:
            Returns (RDSRegressionResult, bootstrap_estimates_list)

        When return_bootstrap_estimates=False and return_node_counts=True:
            Returns (RDSRegressionResult, node_counts_list)

        When return_bootstrap_estimates=True and return_node_counts=True:
            Returns (RDSRegressionResult, bootstrap_estimates_list, node_counts_list)

    Notes
    -------
    ‘chain’ selects ( s ) seeds using SRSWR from all seeds in the original sample, and then retains all nodes in the chains created by each of the resampled seeds.

    In the ‘tree_uni’ method, ( s ) seeds are selected using Simple Random Sampling with Replacement (SRSWR) from all seeds. For each selected seed, this method (A) checks its recruit counts, (B) selects SRSWR of the recruits counts from all recruits identified in Step A, and (C) repeats Steps A and B for each sampled recruit in Step B. (D) Steps A, B, and C continue until reaching the last wave of each chain.

    ‘tree_bi’ selects ( s ) nodes using SRSWR from anywhere in all recruitment chains as seeds. For each selected node, it (A) checks its connected nodes (i.e., both recruiters and recruits) and their count, (B) selects SRSWR of the same node count from all connected nodes identified in Step A, and (C) repeats Steps A and B for each selected node in Step B, but does not resample already resampled nodes. (D) Steps A, B, and C are repeated until reaching the end point of each chain (i.e., either the seed or the recruits of the last wave).


    Examples:
    --------
    # Preprocess data with RDSdata function
    rds_data = RDSdata(data = RDSToolsToyData,
                       unique_id = "ID",
                       redeemed_coupon = "CouponR",
                       issued_coupons = ["Coupon1",
                                         "Coupon2",
                                         "Coupon3"],
                       degree = "Degree")

    # Run the model using data preprocessed by RDSData
    out = RDSlm(formula = "Age~Sex",
                data = rds_data,
                        weight = 'WEIGHT',
                        var_est = 'chain',
                        boot_n = 100)
    print(out)
    """
    # CPU core count check
    if n_cores is not None:
        if not isinstance(n_cores, int) or n_cores < 1:
            raise ValueError("n_cores must be a positive integer")

    # Valid bootstrap methods
    resample_methods = ['chain', 'tree_uni', 'tree_bi']

    # var_est must be None, 'naive', or a bootstrap method
    if var_est is not None and var_est != 'naive' and var_est not in resample_methods:
        raise ValueError(
            "Please specify one of the variance estimation methods: chain, tree_uni, tree_bi"
        )

    # Check if bootstrap is specified but not a valid method
    if boot_n is not None and var_est not in resample_methods:
        raise ValueError("boot_n argument should only be applied when var_est is a bootstrap method.")

    # residual_boot only matters for resampling; ignore it for naive (as in R)
    if var_est not in resample_methods:
        residual_boot = False

    # Default boot_n if bootstrap method is specified but boot_n is not
    if boot_n is None and var_est in resample_methods:
        boot_n = 300

    # Rescale the weight to mean 1 (so the weights sum to the sample size) before
    # branching, so it applies to naive and bootstrap fits alike, as in R. Copy, so
    # the caller's DataFrame is never mutated.
    if weight is not None and scale_weight:
        data = data.copy()
        data[weight] = data[weight] / data[weight].mean()

    # Parse formula to get dependent variable
    formula_parts = formula.split('~')
    if len(formula_parts) != 2:
        raise ValueError("Formula must be in the form 'y ~ x1 + x2'")

    y_var = formula_parts[0].strip()

    # Store original row count
    n_original = len(data)

    # Drop missing values in y_var
    data_valid = data.dropna(subset=[y_var])
    n_analysis = len(data_valid)

    # RDSlm handles LINEAR models only. A categorical / factor response (or a variable with
    # at most two distinct non-null levels) is a logistic case and must be run through
    # RDSglm. Detect that here and stop with a clear pointer instead of silently doing
    # something else. nunique() excludes NaN, so introducing missingness into a binary
    # outcome does not inflate the level count.
    if isinstance(data[y_var].dtype, pd.CategoricalDtype) or data[y_var].nunique() <= 2:
        raise ValueError(
            f"The response '{y_var}' looks categorical/binary (a logistic case). "
            f"RDSlm fits linear models only; use RDSglm for logistic regression."
        )

    # 1. Unweighted or weighted with naive variance estimation
    if var_est == 'naive' or var_est is None:
        # Linear regression. WLS weights are analytic/precision weights (the
        # linear analogue of var_weights), matching R's lm(weights=).
        if weight is None:
            model = smf.ols(formula=formula, data=data_valid)
        else:
            model = smf.wls(formula=formula, data=data_valid, weights=data_valid[weight])

        # Weighted fits use HC0 (White's heteroskedasticity-consistent / robust)
        # standard errors; unweighted fits keep the model-based SEs.
        # use_t=True keeps t-statistics and t-distribution p-values (df = residual
        # df) for the robust fit, as R does (pt(..., df = df.residual)). Without it
        # statsmodels reports z / P>|z| for HC0, which the renaming below does not
        # map, so the t and p columns would be dropped from the output.
        results = model.fit(cov_type='HC0', use_t=True) if weight is not None else model.fit()

        # Extract coefficient table
        coef_df = results.summary2().tables[1].copy()

        # Rename columns to match R output
        coef_df = coef_df.rename(columns={
            'Coef.': 'Estimate',
            'Std.Err.': 'Std.Error',
            't': 't_values',
            'P>|t|': 'p_values'
        })

        # Extract R-squared and F-statistic
        r_squared = [results.rsquared, results.rsquared_adj]
        f_statistic = [results.fvalue, results.df_model, results.df_resid]
        residual_std_error = np.sqrt(results.mse_resid)
        df_resid_val = results.df_resid

        # Create RDSRegressionResult object
        result = RDSRegressionResult(
            coefficients=coef_df,
            r_squared=r_squared,
            f_statistic=f_statistic,
            formula=formula,
            n_original=n_original,
            n_analysis=int(results.nobs),
            is_weighted=(weight is not None),
            var_est_method="Naive" if var_est is None else var_est,
            residual_std_error=residual_std_error,
            df_resid=df_resid_val,
            robust_hc0=(weight is not None and scale_weight),
            logistic_info=None
        )

        if return_bootstrap_estimates:
            if return_node_counts:
                return result, [], []
            return result, []
        if return_node_counts:
            return result, []
        return result

    # 2. Bootstrapped variance estimation
    elif var_est in resample_methods:
        # Fit the model for point estimates (linear)
        if weight is None:
            point_model = smf.ols(formula=formula, data=data_valid)
            point_results = point_model.fit()
        else:
            point_model = smf.wls(formula=formula, data=data_valid, weights=data_valid[weight])
            point_results = point_model.fit()

        # Run bootstrap
        if n_cores is not None:
            # Use optimized parallel bootstrap
            boot_out = RDSBootOptimizedParallel(
                data=data,
                respondent_id='ID',
                seed_id='S_ID',
                seed='SEED',
                recruiter_id='R_ID',
                type=var_est,
                boot_n=boot_n,
                n_cores=n_cores
            )
        else:
            # Use original bootstrap
            boot_out = RDSboot(
                data=data,
                respondent_id='ID',
                seed_id='S_ID',
                seed='SEED',
                recruiter_id='R_ID',
                type=var_est,
                boot_n=boot_n
            )

        merged_data = pd.merge(data, boot_out, on='ID')

        # Residual bootstrap setup.
        # point_results was fit with statsmodels, whose default missing='drop' removes any
        # row missing ANY formula term (the response AND every covariate used) before
        # fitting. So its fitted values / residuals are indexed by exactly the rows that
        # are complete on all formula terms. Mapping those to respondent ID (IDs are
        # unique -> one-to-one) means draws missing a covariate in use carry no residual
        # and are filtered out below -- not only rows missing the response.
        if residual_boot:
            complete_idx = point_results.fittedvalues.index
            data_complete = data_valid.loc[complete_idx].copy()
            ids_complete = data_complete['ID'].to_numpy()
            # Original design rows keyed by ID for fast per-iteration assembly.
            data_complete_by_id = data_complete.set_index('ID')

            # Additive residual bootstrap: keep original fitted values and residuals,
            # matched by ID, to later rebuild y* = fitted + residual.
            fitted_by_id = pd.Series(point_results.fittedvalues.to_numpy(), index=ids_complete)
            resid_by_id = pd.Series(point_results.resid.to_numpy(), index=ids_complete)
            resid_ids = resid_by_id.index.to_numpy()

        # Calculate bootstrap estimates and collect model fit statistics
        bootstrap_estimates = []
        bootstrap_r_squared = []
        bootstrap_adj_r_squared = []
        bootstrap_f_stats = []
        bootstrap_rse = []
        bootstrap_df_resid = []
        node_counts = []
        # Tally of fit errors by message; reported once after the loop instead of
        # printing a line per failed iteration.
        resample_failures = {}

        # Suppress numerical warnings raised on degenerate resamples (e.g. all-identical
        # y values produce divide-by-zero in R2). Such iterations are dropped or their
        # NaNs filtered during aggregation, so the warnings carry no information for the
        # user and would otherwise flood the console.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if residual_boot:
                # ---- Additive residual bootstrap (PI procedure, linear) ----
                # For each network resample: keep the complete-case draws, rebuild the
                # resampled design from those original rows (duplicates included), and
                # match each row to its ORIGINAL residual by ID. Then form
                #   y* = fitted_orig + e_matched  ( = X.beta_hat + e ),
                # which reconstructs the observed y for that row because the residual is
                # matched back to its own ID — the deliberately-redundant y* step. Refit
                # on (X*, y*) to get this iteration's betas; the standard errors are the
                # empirical SD of those per-iteration betas, computed in aggregation
                # exactly as for the case (network) bootstrap.
                for resample_id in boot_out['BOOT_N'].unique():
                    drawn_ids_all = boot_out.loc[boot_out['BOOT_N'] == resample_id, 'ID'].to_numpy()
                    # Keep only drawn IDs that are complete cases (those with a residual).
                    drawn_ids = drawn_ids_all[np.isin(drawn_ids_all, resid_ids)]
                    if len(drawn_ids) == 0:
                        continue

                    try:
                        # Resampled design: the original complete-case rows for the drawn
                        # IDs, one row per draw (duplicates preserved), in draw order.
                        boot_df = data_complete_by_id.loc[drawn_ids].reset_index()

                        # y* = original fitted value + residual, both matched by ID. Since
                        # the residual is the row's own residual, y* equals the observed y;
                        # the step is kept explicit to follow the specified procedure.
                        boot_df[y_var] = (fitted_by_id.loc[drawn_ids].to_numpy()
                                          + resid_by_id.loc[drawn_ids].to_numpy())

                        if weight is None:
                            resample_results = smf.ols(formula=formula, data=boot_df).fit()
                        else:
                            resample_results = smf.wls(formula=formula, data=boot_df,
                                                       weights=boot_df[weight]).fit()

                        # Filtering step: drop a degenerate perfect fit (R² ≈ 1, SSR ≈ 0),
                        # where F is undefined / explodes and the iteration carries no usable
                        # information. The dropped iteration is excluded from the SE (it
                        # never enters bootstrap_estimates), every fit statistic, and
                        # node_counts, so it is counted in Dropped_n — mirroring how the
                        # case method drops its degenerate (singular) resamples via fit errors.
                        if (not np.isfinite(resample_results.fvalue)
                                or resample_results.rsquared >= 0.9999):
                            continue

                        # Collect model fit statistics (linear).
                        bootstrap_r_squared.append(resample_results.rsquared)
                        bootstrap_adj_r_squared.append(resample_results.rsquared_adj)
                        bootstrap_f_stats.append(resample_results.fvalue)
                        bootstrap_rse.append(np.sqrt(resample_results.mse_resid))
                        bootstrap_df_resid.append(resample_results.df_resid)

                        # Per-iteration betas, aggregated downstream exactly as in the
                        # case bootstrap (SE = SD of the bootstrap betas, ddof=1).
                        bootstrap_estimates.append(resample_results.params)
                        # Report the complete-case resample size used in the refit.
                        node_counts.append(len(drawn_ids))
                    except Exception as e:
                        # Skip this bootstrap sample if there's an error. Tallied and
                        # reported once after the loop rather than printed per iteration.
                        resample_failures[str(e)] = resample_failures.get(str(e), 0) + 1
                        continue

            else:
                for resample_id in merged_data['BOOT_N'].unique():
                    resample_data = merged_data[merged_data['BOOT_N'] == resample_id]

                    try:
                        if weight is None:
                            resample_model = smf.ols(formula=formula, data=resample_data)
                            resample_results = resample_model.fit()
                        else:
                            resample_model = smf.wls(formula=formula, data=resample_data, weights=resample_data[weight])
                            resample_results = resample_model.fit()

                        # Collect model fit statistics for linear regression
                        bootstrap_r_squared.append(resample_results.rsquared)
                        bootstrap_adj_r_squared.append(resample_results.rsquared_adj)
                        bootstrap_f_stats.append(resample_results.fvalue)
                        bootstrap_rse.append(np.sqrt(resample_results.mse_resid))
                        bootstrap_df_resid.append(resample_results.df_resid)

                        bootstrap_estimates.append(resample_results.params)
                        node_counts.append(len(resample_data))
                    except Exception as e:
                        # Skip this bootstrap sample if there's an error. Tallied and
                        # reported once after the loop rather than printed per iteration.
                        resample_failures[str(e)] = resample_failures.get(str(e), 0) + 1
                        continue

        # One summary line for everything that was discarded.
        _report_dropped_resamples(resample_failures, boot_n, len(node_counts))

        # Convert to DataFrame for easier handling
        bootstrap_df = pd.DataFrame(bootstrap_estimates)

        # Calculate bootstrap standard errors: se_B(β̂) = sqrt(1/(B-1) * Σ(β̂_r - mean(β̂))^2)
        bootstrap_se = bootstrap_df.std(ddof=1)  # ddof=1 for 1/(B-1) divisor

        # Use ORIGINAL point estimates (not bootstrap mean)
        point_estimates = point_results.params

        # Helper: mean ignoring both NaN and inf (degenerate resamples produce inf
        # for f-statistic when SSR ≈ 0; np.nanmean alone wouldn't filter those).
        def _finite_mean(values):
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            return float(np.mean(arr)) if arr.size > 0 else float('nan')

        # Calculate average degrees of freedom: n̄ - p
        avg_df_resid = _finite_mean(bootstrap_df_resid)

        # Calculate t-statistics: β̂ / se_B(β̂)
        t_values = point_estimates / bootstrap_se

        # Calculate p-values using t-distribution with average df
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_values), df=avg_df_resid))

        # Create coefficient table
        coef_df = pd.DataFrame({
            'Estimate': point_estimates,
            'Std.Error': bootstrap_se,
            't_values': t_values,
            'p_values': p_values
        })

        # Calculate averaged model fit statistics
        # R̄² = mean(R²_r) across bootstrap samples
        avg_r_squared = _finite_mean(bootstrap_r_squared)
        avg_adj_r_squared = _finite_mean(bootstrap_adj_r_squared)
        r_squared = [avg_r_squared, avg_adj_r_squared]

        # F̄ = mean(F_r) across bootstrap samples. Degenerate perfect-fit resamples are
        # already dropped in the loop (residual bootstrap) or error out (case method),
        # so no undefined/exploded F values reach this average.
        avg_f_stat = _finite_mean(bootstrap_f_stats)
        # Use average df from bootstrap samples
        avg_df_model = point_results.df_model  # This stays constant
        f_statistic = [avg_f_stat, avg_df_model, avg_df_resid]

        # RSE = mean(RSE_r) across bootstrap samples
        residual_std_error = _finite_mean(bootstrap_rse)

        # Create RDSRegressionResult object (node statistics calculated in the class)
        result = RDSRegressionResult(
            coefficients=coef_df,
            r_squared=r_squared,
            f_statistic=f_statistic,
            formula=formula,
            n_original=n_original,
            n_analysis=int(point_results.nobs),
            is_weighted=(weight is not None),
            var_est_method=var_est,
            bootstrap_estimates=bootstrap_estimates,
            node_counts=node_counts,
            n_iterations=boot_n,
            residual_std_error=residual_std_error,
            results_object=point_results,
            df_resid=avg_df_resid,
            logistic_info=None,
            residual_bootstrap=residual_boot
        )

        if return_bootstrap_estimates:
            if return_node_counts:
                return result, bootstrap_estimates, node_counts
            return result, bootstrap_estimates
        if return_node_counts:
            return result, node_counts
        return result

    raise ValueError("Invalid var_est option provided. Use 'naive' or a bootstrap method.")


def RDSglm(formula, data, weight=None, scale_weight=True, var_est=None, boot_n=None, n_cores=None,
                   return_bootstrap_estimates=False, return_node_counts=False, residual_boot=True):
    """
    Logistic Regression Modeling with Respondent Driven Sampling (RDS) Sample Data

    This function mimics the glm function (family = binomial) in R stats package with
    capabilities to handle RDS data in logistic model estimation. Standard errors of
    regression coefficients are calculated using naive or resampling approaches from 'RDSboot'.

    The dependent variable must be binary (character, factor, or a variable with exactly two
    distinct non-null levels). For a numeric / continuous outcome (linear regression), use
    RDSlm instead — this function raises a ValueError in that case, mirroring the lm / glm
    split in R.

    Outcome coding
    --------------
    A two-level response is recoded to an explicit 0/1 column before fitting, using a single
    predictable convention: the alphabetically-first level becomes 0 (baseline / reference)
    and the second becomes 1 (success). This matches the predictor-side convention (where the
    alphabetically-first factor level is the dropped baseline) and models

        log( P(Y = success) / P(Y = baseline) ) = X . beta   (log-odds scale).

    A response the user already supplied as numeric 0/1 is left as coded (success = 1,
    baseline = 0). The output states the modeled direction explicitly, e.g.
    "Coefficients: log-odds of M vs. reference F".

    Parameters:
    -----------
    formula : str
        Description of the model with dependent and independent variables. (e.g., "y ~ x1 + x2")
        The dependent variable must be binary; a numeric/continuous response raises a
        ValueError directing you to RDSlm.
    data : pandas.DataFrame
        The output DataFrame from RDSdata
    weight : str, optional
        Name of the weight variable.
        User specified weight variable for a weighted analysis.
        When set to None, the function performs an unweighted analysis.
    scale_weight : bool, optional
        If True (the default) and weight is given, the weights are rescaled so that
        they sum to the sample size. Ignored when weight is None. When weights are
        used with var_est='naive', standard errors of the regression coefficients come
        from the sandwich estimator (HC0); with a bootstrap var_est, standard errors
        are computed from the bootstrapped estimates of the regression coefficients.
    var_est : str, optional
        One of the bootstrap types or the delta (naive) method.
        By default, the function calculates naive standard errors.
        Variance estimation options include 'naive' or bootstrap methods: 'chain', 'tree_uni', 'tree_bi'
    boot_n : int, optional
        Specifies the number of resample iterations.
        Note that this argument is None when var_est = 'naive'.
        Required for bootstrap methods, default 300
    n_cores : int, optional
        Number of CPU cores to use for parallel bootstrap processing.
        If specified, uses optimized parallel bootstrap. If None, uses
        standard sequential bootstrap.
    return_bootstrap_estimates : bool, optional
        If True, return bootstrap coefficient estimates along with main results (only for bootstrap methods)
    return_node_counts : bool, optional
        If True, return sample size per iteration along with main results (only for bootstrap methods)
    residual_boot : bool, optional
        If True (the default), use a residual bootstrap; set to False to use the case
        (network) bootstrap instead. Only applies when var_est is a bootstrap method;
        ignored for naive standard errors. The reported coefficient
        estimates are the original (complete-case) fit betas and the standard errors are the
        standard deviation of the per-iteration betas (ddof=1), aggregated exactly as the case
        bootstrap does.

        Residual bootstrap:
          Because the response is binary, y* must be 0/1: p is estimated first and y*
          is drawn from that fitted probability.
          1. Fit the model once on the original (complete-case) data to obtain the
             coefficients (betas).
          2. Network-bootstrap the original data and keep the complete cases per iteration.
          3. For each iteration, build the resampled design X* (aligned to the original
             coefficient names; factor levels absent from the resample contribute zero
             columns), compute the fitted probabilities from the ORIGINAL betas,
             p_hat = 1 / (1 + exp(-X*.beta_hat)), then draw y* ~ Bernoulli(p_hat) so the
             synthetic response is guaranteed 0/1. Refit the logistic model on (X*, y*) to
             obtain that iteration's betas, aligning them back to the original coefficient
             names (levels missing from the refit are recorded as NaN and ignored, na-safe,
             in the SD).
          Iterations that fail to fit (e.g. an all-0 or all-1 y* draw / perfect
          separation) are dropped (filtering step).

        Dropped iterations are excluded from the standard errors, the model-fit
        statistics, and the resample summary, and are counted in Dropped_n.

    Returns:
    --------
    RDSRegressionResult or tuple
        An RDSRegressionResult object. Printing it (print(out)) renders the formatted
        summary; the underlying values are available as the attributes below.

        Note for R users: this object is NOT the named list returned by RDSglm() in R.
        There are no .model_fit, .additional_info, .resample_summary or
        .resample_estimates attributes -- those are sections of the printed output,
        backed by the attributes listed here.

        Model and coefficients
            formula : str
                The model formula used for the estimation.
            coefficients : pandas.DataFrame
                Point estimates, standard errors, z-values, and p-values for each
                coefficient on the log-odds scale, in columns 'Estimate', 'Std.Error',
                'z value', 'p_values'. Note the column is 'z value' (with a space), not
                't_values' as in RDSlm.
            results_object : statsmodels results or None
                The fitted statsmodels GLM object for the point estimates. None for
                var_est='naive'.

        Model fit (the "model_fit" section of the printed output)
            logistic_info : dict
                Keys: 'null_deviance', 'residual_deviance', 'df_null', 'df_resid', 'aic',
                'success_label', 'baseline_label'. The two label keys record which outcome
                level is modeled as the success (1) relative to the baseline (0), and drive
                the "log-odds of <success> vs. reference <baseline>" line in the output.
                Under a bootstrap var_est the deviances, AIC and df_resid are means over the
                retained iterations, not the original-fit values; df_null comes from the
                original fit.
            df_resid : float
                Residual degrees of freedom (mean over retained iterations under a
                bootstrap var_est). Not used for the p-values, which are computed on the
                normal scale.
            residual_std_error : None
                Always None for logistic fits; this is how the printer selects the
                deviance/AIC layout instead of the R-squared layout.
            r_squared, f_statistic : list of nan
                Placeholders only; not defined for logistic regression.

        Estimation settings (the "additional_info" section of the printed output)
            var_est_method : str
                Variance estimation method ('Naive' when var_est is None).
            is_weighted : bool
                Whether a weighted analysis was used.
            n_original : int
                Total number of observations in the input data (printed as Data_n).
            n_analysis : int
                Number of observations used in the analysis, after NA removal across all
                formula terms (printed as Analysis_n).
            n_iterations : int or None
                Number of resampling iterations REQUESTED (i.e. boot_n). None for
                var_est='naive'.
            residual_bootstrap : bool
                Whether the residual bootstrap was used instead of the case bootstrap.

        Resampling (the "resample_summary" section of the printed output)
            bootstrap_estimates : list of pandas.Series
                Coefficient estimates for each RETAINED resampling iteration. Empty for
                var_est='naive'. Returned separately when return_bootstrap_estimates=True.
            node_counts : list of int
                Resample size for each retained iteration. Empty for var_est='naive'.
                Returned separately when return_node_counts=True.
            mean_nodes, min_nodes, q1_nodes, median_nodes, q3_nodes, max_nodes
                Descriptive summary of node_counts. All None for var_est='naive'.

        There is no Dropped_n attribute: the printed value is derived as
        n_iterations - len(node_counts), i.e. the number of requested iterations that were
        discarded (fit failure, or the separation filters under residual_boot). Dropped
        iterations are excluded from the standard errors, the averaged model-fit
        statistics, and the resample summary.

        When return_bootstrap_estimates=False and return_node_counts=False (default):
            Returns RDSRegressionResult object only

        When return_bootstrap_estimates=True and return_node_counts=False:
            Returns (RDSRegressionResult, bootstrap_estimates_list)

        When return_bootstrap_estimates=False and return_node_counts=True:
            Returns (RDSRegressionResult, node_counts_list)

        When return_bootstrap_estimates=True and return_node_counts=True:
            Returns (RDSRegressionResult, bootstrap_estimates_list, node_counts_list)

    Notes
    -------
    ‘chain’ selects ( s ) seeds using SRSWR from all seeds in the original sample, and then retains all nodes in the chains created by each of the resampled seeds.

    In the ‘tree_uni’ method, ( s ) seeds are selected using Simple Random Sampling with Replacement (SRSWR) from all seeds. For each selected seed, this method (A) checks its recruit counts, (B) selects SRSWR of the recruits counts from all recruits identified in Step A, and (C) repeats Steps A and B for each sampled recruit in Step B. (D) Steps A, B, and C continue until reaching the last wave of each chain.

    ‘tree_bi’ selects ( s ) nodes using SRSWR from anywhere in all recruitment chains as seeds. For each selected node, it (A) checks its connected nodes (i.e., both recruiters and recruits) and their count, (B) selects SRSWR of the same node count from all connected nodes identified in Step A, and (C) repeats Steps A and B for each selected node in Step B, but does not resample already resampled nodes. (D) Steps A, B, and C are repeated until reaching the end point of each chain (i.e., either the seed or the recruits of the last wave).


    Examples:
    --------
    # Preprocess data with RDSdata function
    rds_data = RDSdata(data = RDSToolsToyData,
                       unique_id = "ID",
                       redeemed_coupon = "CouponR",
                       issued_coupons = ["Coupon1",
                                         "Coupon2",
                                         "Coupon3"],
                       degree = "Degree")

    # Run the model using data preprocessed by RDSData
    out = RDSglm(formula = "Sex~Age",
                 data = rds_data,
                         weight = 'WEIGHT',
                         var_est = 'chain',
                         boot_n = 100)
    print(out)
    """
    # CPU core count check
    if n_cores is not None:
        if not isinstance(n_cores, int) or n_cores < 1:
            raise ValueError("n_cores must be a positive integer")

    # Valid bootstrap methods
    resample_methods = ['chain', 'tree_uni', 'tree_bi']

    # var_est must be None, 'naive', or a bootstrap method
    if var_est is not None and var_est != 'naive' and var_est not in resample_methods:
        raise ValueError(
            "Please specify one of the variance estimation methods: chain, tree_uni, tree_bi"
        )

    # Check if bootstrap is specified but not a valid method
    if boot_n is not None and var_est not in resample_methods:
        raise ValueError("boot_n argument should only be applied when var_est is a bootstrap method.")

    # residual_boot only matters for resampling; ignore it for naive (as in R)
    if var_est not in resample_methods:
        residual_boot = False

    # Default boot_n if bootstrap method is specified but boot_n is not
    if boot_n is None and var_est in resample_methods:
        boot_n = 300

    # Rescale the weight to mean 1 (so the weights sum to the sample size) before
    # branching, so it applies to naive and bootstrap fits alike, as in R. Copy, so
    # the caller's DataFrame is never mutated.
    if weight is not None and scale_weight:
        data = data.copy()
        data[weight] = data[weight] / data[weight].mean()

    # Parse formula to get dependent variable
    formula_parts = formula.split('~')
    if len(formula_parts) != 2:
        raise ValueError("Formula must be in the form 'y ~ x1 + x2'")

    y_var = formula_parts[0].strip()

    # Store original row count
    n_original = len(data)

    # Drop missing values in y_var
    data_valid = data.dropna(subset=[y_var])
    n_analysis = len(data_valid)

    # RDSglm handles LOGISTIC (binary) models only. A numeric / continuous response is a
    # linear case and must be run through RDSlm. A response is treated as binary when it is
    # categorical/factor OR has at most two distinct non-null levels. nunique() excludes NaN,
    # so introducing missingness into a binary outcome does not inflate the level count.
    if not (isinstance(data[y_var].dtype, pd.CategoricalDtype) or data[y_var].nunique() <= 2):
        raise ValueError(
            f"The response '{y_var}' looks numeric/continuous (a linear case). "
            f"RDSglm fits logistic models only; use RDSlm for linear regression."
        )

    # Recode a two-level response to an explicit 0/1 column BEFORE any fitting so that every
    # downstream fit (naive, bootstrap point fit, and case-method resamples) uses a single,
    # predictable convention: alphabetically-first level -> 0 (baseline), second -> 1
    # (success). This avoids patsy's two-column response encoding, whose Binomial
    # "success = column 0" rule would otherwise make the alphabetically-first level the
    # modeled event -- the opposite of the predictor-side baseline convention. A response
    # already supplied as 0/1 is left as the user coded it.
    mapped_outcome, success_label, baseline_label = _prepare_binary_outcome(data[y_var])
    if mapped_outcome is not None:
        # Work on a copy so the caller's DataFrame is never mutated. Recoding maps every
        # existing (non-null) level to 0/1 and introduces no new missingness, so n_analysis
        # is unchanged; data_valid is rebuilt for consistency.
        data = data.copy()
        data[y_var] = mapped_outcome
        data_valid = data.dropna(subset=[y_var])
        n_analysis = len(data_valid)

    # 1. Unweighted or weighted with naive variance estimation
    if var_est == 'naive' or var_est is None:
        # Complete cases on the model variables, mirroring R's glm() na.omit: this
        # keeps the outcome, design, and weight vector the same length.
        data_fit = data_valid.dropna(subset=_formula_all_vars(formula, data_valid))

        # Logistic regression using GLM instead of smf.logit for proper weighting
        y, X = patsy.dmatrices(formula, data_fit, return_type='dataframe')

        # var_weights (analytic/precision weights), NOT freq_weights: this keeps
        # the real sample size and matches R's glm(weights=) plus
        # sandwich::vcovHC. freq_weights would treat the weight as a replication
        # count and inflate the effective n.
        if weight is None:
            model = sm.GLM(y, X, family=sm.families.Binomial())
        else:
            model = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=data_fit[weight])

        # No penalized fallback here. A separated model has no finite MLE, and
        # substituting a ridge fit would report shrunken estimates alongside standard
        # errors that are not the MLE standard errors, with nothing in the output saying
        # so. There is no iteration to drop in the single-fit case, so the failure is
        # surfaced instead.
        # Weighted fits use HC0 (White's heteroskedasticity-consistent / robust)
        # standard errors, matching R's sandwich::vcovHC(type="HC0"); unweighted
        # fits keep the model-based SEs.
        results = model.fit(cov_type='HC0') if weight is not None else model.fit()

        # Extract coefficient table
        coef_df = results.summary2().tables[1].copy()

        # Rename columns to match R output
        coef_df = coef_df.rename(columns={
            'Coef.': 'Estimate',
            'Std.Err.': 'Std.Error',
            'z': 'z value',
            'P>|z|': 'p_values'
        })

        # GLM doesn't have R-squared / F-statistic
        r_squared = [np.nan, np.nan]
        f_statistic = [np.nan, np.nan, np.nan]
        residual_std_error = None
        df_resid_val = results.df_resid

        logistic_info = {
            'null_deviance': results.llnull * -2,
            'residual_deviance': results.llf * -2,
            'df_null': results.df_model + results.df_resid,
            'df_resid': results.df_resid,
            'aic': results.aic,
            'success_label': success_label,
            'baseline_label': baseline_label
        }

        # Create RDSRegressionResult object
        result = RDSRegressionResult(
            coefficients=coef_df,
            r_squared=r_squared,
            f_statistic=f_statistic,
            formula=formula,
            n_original=n_original,
            n_analysis=int(results.nobs),
            is_weighted=(weight is not None),
            var_est_method="Naive" if var_est is None else var_est,
            residual_std_error=residual_std_error,
            df_resid=df_resid_val,
            robust_hc0=(weight is not None and scale_weight),
            logistic_info=logistic_info
        )

        if return_bootstrap_estimates:
            if return_node_counts:
                return result, [], []
            return result, []
        if return_node_counts:
            return result, []
        return result

    # 2. Bootstrapped variance estimation
    elif var_est in resample_methods:
        # Complete cases on the model variables (R's glm() na.omit) so the outcome,
        # design, and weight vector stay the same length.
        data_fit = data_valid.dropna(subset=_formula_all_vars(formula, data_valid))

        # Fit the model for point estimates (logistic, via GLM for proper weighting)
        y, X = patsy.dmatrices(formula, data_fit, return_type='dataframe')

        if weight is None:
            point_model = sm.GLM(y, X, family=sm.families.Binomial())
        else:
            point_model = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=data_fit[weight])

        # No penalized fallback here either. These betas are the reported Estimate column
        # and, under residual_boot, generate every p_hat, so a substituted ridge fit would
        # silently contaminate the point estimates and the whole residual bootstrap.
        point_results = point_model.fit()

        # Run bootstrap
        if n_cores is not None:
            # Use optimized parallel bootstrap
            boot_out = RDSBootOptimizedParallel(
                data=data,
                respondent_id='ID',
                seed_id='S_ID',
                seed='SEED',
                recruiter_id='R_ID',
                type=var_est,
                boot_n=boot_n,
                n_cores=n_cores
            )
        else:
            # Use original bootstrap
            boot_out = RDSboot(
                data=data,
                respondent_id='ID',
                seed_id='S_ID',
                seed='SEED',
                recruiter_id='R_ID',
                type=var_est,
                boot_n=boot_n
            )

        merged_data = pd.merge(data, boot_out, on='ID')

        # Residual bootstrap setup.
        # point_results was fit with statsmodels, whose default missing='drop' removes any
        # row missing ANY formula term (the response AND every covariate used) before
        # fitting. So its fitted values are indexed by exactly the rows that are complete on
        # all formula terms. Mapping those to respondent ID (IDs are unique -> one-to-one)
        # means draws missing a covariate in use carry no design row and are filtered out
        # below -- not only rows missing the response.
        if residual_boot:
            complete_idx = point_results.fittedvalues.index
            data_complete = data_valid.loc[complete_idx].copy()
            ids_complete = data_complete['ID'].to_numpy()
            # Original design rows keyed by ID for fast per-iteration assembly.
            data_complete_by_id = data_complete.set_index('ID')

            # Keep the ORIGINAL betas and the model right-hand side so each resample's fitted
            # probabilities can be formed from the original coefficients before drawing
            # y* ~ Bernoulli(p_hat).
            orig_params = point_results.params
            rhs_formula = formula.split('~', 1)[1].strip()

        # Calculate bootstrap estimates and collect model fit statistics
        bootstrap_estimates = []
        bootstrap_df_resid = []
        bootstrap_null_deviance = []
        bootstrap_residual_deviance = []
        bootstrap_aic = []
        node_counts = []
        _SEP_TOL = 1e-6  # a fitted probability within this of 0 or 1 => separation
        # Tally of fit errors by message; reported once after the loop instead of
        # printing a line per failed iteration.
        resample_failures = {}

        # Suppress numerical warnings raised on degenerate resamples, including
        # statsmodels' PerfectSeparationWarning. Separated resamples are detected and
        # dropped explicitly below, so the per-iteration warning carries no information
        # for the user and would otherwise flood the console.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if residual_boot:
                # ---- Residual bootstrap, logistic ----
                # Because the outcome is binary, y* must be 0/1: p is estimated
                # first. For each network
                # resample, build the resampled design X* from the drawn complete-case
                # rows, form the fitted probabilities from the ORIGINAL betas,
                #   p_hat = 1 / (1 + exp(-X*.beta_hat)),
                # then draw y* ~ Bernoulli(p_hat) so the synthetic response is 0/1.
                # Refit the logistic model on (X*, y*), align the refit betas back to the
                # original coefficient names, and aggregate the SE as the SD of the
                # per-iteration betas — exactly as for the case (network) bootstrap.
                for resample_id in boot_out['BOOT_N'].unique():
                    drawn_ids_all = boot_out.loc[boot_out['BOOT_N'] == resample_id, 'ID'].to_numpy()
                    # Keep only drawn IDs that are complete cases on all formula terms.
                    drawn_ids = drawn_ids_all[np.isin(drawn_ids_all, ids_complete)]
                    if len(drawn_ids) == 0:
                        continue

                    try:
                        # Resampled design rows: the original complete-case rows for the
                        # drawn IDs, one row per draw (duplicates preserved), in draw order.
                        boot_df = data_complete_by_id.loc[drawn_ids].reset_index()

                        # Build the resample design matrix from the model RHS (patsy adds
                        # the intercept), matching how the original betas were named.
                        X_boot = patsy.dmatrix(rhs_formula, boot_df, return_type='dataframe')

                        # Align X* to the original coefficient names: factor levels absent
                        # from this resample contribute an all-zero column so that
                        # X*.beta_hat is always well defined.
                        X_aligned = pd.DataFrame(0.0, index=X_boot.index, columns=orig_params.index)
                        matched_cols = X_aligned.columns.intersection(X_boot.columns)
                        X_aligned[matched_cols] = X_boot[matched_cols]

                        # Fitted probabilities from the ORIGINAL betas, then y* ~ Bernoulli.
                        # expit is the numerically stable 1 / (1 + exp(-eta)).
                        eta = X_aligned.to_numpy() @ orig_params.to_numpy()
                        p_hat = expit(eta)
                        y_star = np.random.binomial(n=1, p=p_hat)

                        # Trigger 1: an all-0 or all-1 y* draw perfectly separates the
                        # intercept, so no finite MLE exists. Skip the iteration.
                        if np.all(y_star == y_star[0]):
                            continue

                        # Refit the logistic model on (X*, y*). Use X_boot's own columns so
                        # the design is full rank for this resample; align betas afterward.
                        if weight is None:
                            resample_model = sm.GLM(y_star, X_boot, family=sm.families.Binomial())
                        else:
                            w_boot = boot_df.loc[X_boot.index, weight]
                            resample_model = sm.GLM(y_star, X_boot, family=sm.families.Binomial(),
                                                    var_weights=w_boot)

                        # Drop separated resamples instead of silently penalizing them.
                        # A separated resample (e.g. a rare factor level whose y* is
                        # constant) has NO finite MLE for at least one coefficient. Rather
                        # than let it run off to a huge value or shrink it with an arbitrary
                        # ridge penalty, we skip the iteration. Two triggers:
                        #   (2a) the fit itself fails/raises (e.g. PerfectSeparationError), or
                        #   (2b) the fit converges but its fitted probabilities touch 0 or 1
                        #        within tolerance -- the statistical signature of separation
                        #        (this is what catches the rare-level case where glm still
                        #        "converges" to a large coefficient).
                        try:
                            resample_results = resample_model.fit()
                        except Exception:
                            continue

                        if not getattr(resample_results, 'converged', True):
                            continue

                        fitted_p = np.asarray(resample_results.fittedvalues, dtype=float)
                        if fitted_p.size == 0 or \
                                not np.all(np.isfinite(fitted_p)) or \
                                np.nanmin(fitted_p) < _SEP_TOL or \
                                np.nanmax(fitted_p) > 1.0 - _SEP_TOL:
                            continue

                        # Align refit betas back to the original coefficient names; levels
                        # missing from this refit are NaN and ignored (na-safe) in the SD.
                        coef_aligned = pd.Series(np.nan, index=orig_params.index)
                        matched_coef = orig_params.index.intersection(resample_results.params.index)
                        coef_aligned.loc[matched_coef] = resample_results.params.loc[matched_coef]

                        # Collect logistic model fit statistics (aggregated downstream just
                        # like the logistic case bootstrap).
                        bootstrap_df_resid.append(resample_results.df_resid)
                        bootstrap_null_deviance.append(resample_results.llnull * -2)
                        bootstrap_residual_deviance.append(resample_results.llf * -2)
                        bootstrap_aic.append(resample_results.aic)

                        # Per-iteration betas; SE = SD of the bootstrap betas (ddof=1).
                        bootstrap_estimates.append(coef_aligned)
                        # Report the complete-case resample size used in the refit.
                        node_counts.append(len(drawn_ids))
                    except Exception as e:
                        # Skip this bootstrap sample if there's an error. Tallied and
                        # reported once after the loop rather than printed per iteration.
                        resample_failures[str(e)] = resample_failures.get(str(e), 0) + 1
                        continue

            else:
                for resample_id in merged_data['BOOT_N'].unique():
                    resample_data = merged_data[merged_data['BOOT_N'] == resample_id]
                    # Complete cases on the model variables, mirroring R's
                    # group <- group[complete.cases(group[, all.vars(formula)]), ].
                    # Keeps the design and weight vector the same length.
                    resample_data = resample_data.dropna(subset=_formula_all_vars(formula, resample_data))

                    try:
                        # Logistic regression using GLM for proper weighting
                        y_resample, X_resample = patsy.dmatrices(formula, resample_data, return_type='dataframe')

                        if weight is None:
                            resample_model = sm.GLM(y_resample, X_resample, family=sm.families.Binomial())
                        else:
                            resample_model = sm.GLM(y_resample, X_resample, family=sm.families.Binomial(),
                                                    var_weights=resample_data[weight])

                        # Drop separated resamples instead of penalizing them, matching the
                        # residual branch. A separated resample (e.g. a sparse factor level
                        # whose outcome is constant among the drawn rows) has NO finite MLE
                        # for at least one coefficient. Previously such a fit was either
                        # retained at full magnitude or replaced by a ridge fit; both are
                        # wrong. Retaining it inflates the bootstrap SD -- this is the
                        # source of the runaway large-negative coefficients -- and the ridge
                        # fallback shrank estimates toward zero, deflating it instead.
                        # Two triggers:
                        #   (1) the fit itself fails/raises (e.g. PerfectSeparationError), or
                        #   (2) the fit "converges" but its fitted probabilities touch 0 or 1
                        #       within tolerance -- the statistical signature of separation.
                        #       IRLS usually converges to a large finite coefficient under
                        #       separation rather than raising, so (2) is what actually
                        #       catches the common case; (1) alone would miss it.
                        try:
                            resample_results = resample_model.fit()
                        except Exception:
                            continue

                        if not getattr(resample_results, 'converged', True):
                            continue

                        fitted_p = np.asarray(resample_results.fittedvalues, dtype=float)
                        if fitted_p.size == 0 or \
                                not np.all(np.isfinite(fitted_p)) or \
                                np.nanmin(fitted_p) < _SEP_TOL or \
                                np.nanmax(fitted_p) > 1.0 - _SEP_TOL:
                            continue

                        # Collect logistic regression statistics
                        bootstrap_df_resid.append(resample_results.df_resid)
                        bootstrap_null_deviance.append(resample_results.llnull * -2)
                        bootstrap_residual_deviance.append(resample_results.llf * -2)
                        bootstrap_aic.append(resample_results.aic)

                        bootstrap_estimates.append(resample_results.params)
                        node_counts.append(len(resample_data))
                    except Exception as e:
                        # Skip this bootstrap sample if there's an error. Tallied and
                        # reported once after the loop rather than printed per iteration.
                        resample_failures[str(e)] = resample_failures.get(str(e), 0) + 1
                        continue

        # One summary line for everything that was discarded.
        _report_dropped_resamples(resample_failures, boot_n, len(node_counts))

        # Convert to DataFrame for easier handling
        bootstrap_df = pd.DataFrame(bootstrap_estimates)

        # Calculate bootstrap standard errors: se_B(β̂) = sqrt(1/(B-1) * Σ(β̂_r - mean(β̂))^2)
        bootstrap_se = bootstrap_df.std(ddof=1)  # ddof=1 for 1/(B-1) divisor

        # Use ORIGINAL point estimates (not bootstrap mean)
        point_estimates = point_results.params

        # Helper: mean ignoring both NaN and inf.
        def _finite_mean(values):
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            return float(np.mean(arr)) if arr.size > 0 else float('nan')

        # Calculate average degrees of freedom: n̄ - p
        avg_df_resid = _finite_mean(bootstrap_df_resid)

        # Calculate z-statistics: β̂ / se_B(β̂)
        z_values = point_estimates / bootstrap_se

        # Calculate p-values using the normal distribution
        p_values = 2 * (1 - stats.norm.cdf(np.abs(z_values)))

        # Create coefficient table (log-odds scale)
        coef_df = pd.DataFrame({
            'Estimate': point_estimates,
            'Std.Error': bootstrap_se,
            'z value': z_values,
            'p_values': p_values
        })

        # No R-squared / F-statistic for logistic
        r_squared = [np.nan, np.nan]
        f_statistic = [np.nan, np.nan, np.nan]
        residual_std_error = None

        # Calculate averaged logistic regression statistics
        # D̄₀ = mean(D₀_r) - average null deviance
        avg_null_deviance = _finite_mean(bootstrap_null_deviance)
        # D̄_res = mean(D_res_r) - average residual deviance
        avg_residual_deviance = _finite_mean(bootstrap_residual_deviance)
        # ĀIC = mean(AIC_r) - average AIC
        avg_aic = _finite_mean(bootstrap_aic)

        # df_null stays constant (it's based on model structure)
        df_null = point_results.df_model + point_results.df_resid

        logistic_info = {
            'null_deviance': avg_null_deviance,
            'residual_deviance': avg_residual_deviance,
            'df_null': df_null,
            'df_resid': avg_df_resid,
            'aic': avg_aic,
            'success_label': success_label,
            'baseline_label': baseline_label
        }

        # Create RDSRegressionResult object (node statistics calculated in the class)
        result = RDSRegressionResult(
            coefficients=coef_df,
            r_squared=r_squared,
            f_statistic=f_statistic,
            formula=formula,
            n_original=n_original,
            n_analysis=int(point_results.nobs),
            is_weighted=(weight is not None),
            var_est_method=var_est,
            bootstrap_estimates=bootstrap_estimates,
            node_counts=node_counts,
            n_iterations=boot_n,
            residual_std_error=residual_std_error,
            results_object=point_results,
            df_resid=avg_df_resid,
            logistic_info=logistic_info,
            residual_bootstrap=residual_boot
        )

        if return_bootstrap_estimates:
            if return_node_counts:
                return result, bootstrap_estimates, node_counts
            return result, bootstrap_estimates
        if return_node_counts:
            return result, node_counts
        return result

    raise ValueError("Invalid var_est option provided. Use 'naive' or a bootstrap method.")