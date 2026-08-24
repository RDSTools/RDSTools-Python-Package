import pandas as pd
import numpy as np
from .bootstrap import RDSboot
from .parallel_bootstrap import RDSBootOptimizedParallel


class RDSTableResult:
    """Custom class that displays RDS table results in a formatted way"""

    def __init__(self, prop_table=None, se_table=None, results=None, formula=None,
                 n_original=None, n_analysis=None, is_weighted=False, var_est_method='naive',
                 bootstrap_tables=None, node_counts=None, n_iterations=None,
                 margins=3, cross_tab=None):

        # Store calculated values as attributes
        self.prop_table = prop_table
        self.se_table = se_table
        self.results = results  # For one-way tables
        self.formula = formula
        self.n_original = n_original  # Always len(data)
        self.n_analysis = n_analysis if n_analysis is not None else n_original
        self.is_weighted = is_weighted
        self.var_est_method = var_est_method
        self.bootstrap_tables = bootstrap_tables or []
        self.node_counts = node_counts or []
        self.n_iterations = n_iterations
        self.margins = margins
        self.cross_tab = cross_tab  # Actual unweighted counts

        # Cell counts are ALWAYS the actual unweighted counts
        if prop_table is not None:
            self.cell_counts = {}
            for row_idx in prop_table.index:
                for col_idx in prop_table.columns:
                    if cross_tab is not None and row_idx in cross_tab.index and col_idx in cross_tab.columns:
                        self.cell_counts[(row_idx, col_idx)] = int(cross_tab.loc[row_idx, col_idx])
                    else:
                        self.cell_counts[(row_idx, col_idx)] = 0
        else:
            self.cell_counts = None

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
        if self.formula:
            lines.append("Call:")
            lines.append(f"{self.formula}")
            # Calculate appropriate line length based on table type
            if self.results is not None:  # One-way table
                line_length = 41
            else:  # Two-way table
                line_length = self._calculate_table_width(self.prop_table.columns)
            lines.append("-" * line_length)

        # Determine if one-way or two-way table
        if self.results is not None:
            # One-way table
            lines.extend(self._format_one_way_table())
        else:
            # Two-way table
            lines.extend(self._format_two_way_table())

        lines.append("")

        # Add metadata
        lines.extend(self._format_metadata())

        return "\n".join(lines)

    def _format_one_way_table(self):
        """Format one-way table with n, %, (SE) columns"""
        lines = []

        # Get proportions and standard errors
        proportions = self.results['Proportions']
        se_values = self.results['SE']
        counts = self.results['Counts']  # Actual unweighted counts

        # Create formatted table
        lines.append(f"{'':>15} {'n':>8} {'%':>8} {'(SE)'}")
        lines.append("-" * 41)

        for category in proportions.index:
            count = int(counts[category])  # Use actual count
            prop = proportions[category] * 100  # Convert to percentage
            se = se_values[category] * 100  # Convert to percentage

            lines.append(f"{str(category):>15} {count:>8} {prop:>7.1f} ({se:.2f})")

        # Add total row - no SE for total
        lines.append("-" * 41)
        lines.append(f"{'TOTAL':>15} {round(self.n_analysis):>8} {'100.0':>8}")

        return lines

    def _format_two_way_table(self):
        """Format two-way table with n, %, (SE) for each cell"""
        lines = []

        prop_table = self.prop_table
        se_table = self.se_table

        # Create header
        header_parts = [""]
        for col in prop_table.columns:
            header_parts.extend([str(col), "", ""])  # Three columns per category
        header_parts.extend(["TOTAL", "", ""])

        lines.append(self._create_table_header(header_parts))
        lines.append(self._create_subheader(prop_table.columns))
        lines.append("-" * self._calculate_table_width(prop_table.columns))

        # Add data rows
        for row_idx in prop_table.index:
            row_parts = [str(row_idx)]

            # Use actual unweighted counts
            for col_idx in prop_table.columns:
                count = self.cell_counts[(row_idx, col_idx)]
                prop = prop_table.loc[row_idx, col_idx] * 100
                se = se_table.loc[row_idx, col_idx] * 100
                row_parts.extend([f"{count}", f"{prop:.1f}", f"({se:.2f})"])

            # Row total - calculate from actual counts
            row_total_count = sum(self.cell_counts[(row_idx, col_idx)] for col_idx in prop_table.columns)

            if self.margins == 1:  # Row proportions - always 100%
                row_total_pct = "100.0"
            elif self.margins == 2:  # Column proportions - row totals should be N/A
                row_total_pct = "N/A"
            else:  # Cell proportions (margins == 3)
                row_total_pct = f"{sum(prop_table.loc[row_idx, col_idx] * 100 for col_idx in prop_table.columns):.1f}"

            row_parts.extend([f"{row_total_count}", row_total_pct])
            lines.append(self._format_table_row(row_parts))

        # Add total row
        lines.append("-" * self._calculate_table_width(prop_table.columns))
        total_parts = ["TOTAL"]

        # Column totals - calculate from actual counts
        for col_idx in prop_table.columns:
            col_total_count = sum(self.cell_counts[(row_idx, col_idx)] for row_idx in prop_table.index)

            if self.margins == 2:  # Column proportions - always 100%
                col_total_pct = "100.0"
            elif self.margins == 1:  # Row proportions - column totals should be N/A
                col_total_pct = "N/A"
            else:  # Cell proportions (margins == 3)
                col_total_pct = f"{sum(prop_table.loc[row_idx, col_idx] * 100 for row_idx in prop_table.index):.1f}"

            total_parts.extend([f"{col_total_count}", col_total_pct, ""])

        # Grand total
        total_parts.extend([f"{round(self.n_analysis)}", "100.0"])

        lines.append(self._format_total_row(total_parts))
        return lines

    def _create_table_header(self, header_parts):
        """Create the main header row for two-way table"""
        formatted_parts = []
        formatted_parts.append(f"{header_parts[0]:>12}")

        for i in range(1, len(header_parts) - 3, 3):
            col_name = header_parts[i]
            formatted_parts.append(f"{col_name:>20}")

        formatted_parts.append(f"{'TOTAL':>20}")

        return "".join(formatted_parts)

    def _create_subheader(self, columns):
        """Create the subheader row with n, %, (SE)"""
        parts = []
        parts.append(f"{'':>12}")

        for _ in columns:
            parts.append(f"{'n':>6}{'%':>7}{'(SE)':>7}")

        parts.append(f"{'n':>10}{'%':>10}")

        return "".join(parts)

    def _format_table_row(self, row_parts):
        """Format a data row for the two-way table"""
        formatted = []
        formatted.append(f"{row_parts[0]:>12}")

        i = 1
        col_count = 0
        num_data_cols = len(self.prop_table.columns)

        while i < len(row_parts):
            if col_count < num_data_cols:
                if i + 2 < len(row_parts):
                    formatted.append(f"{row_parts[i]:>6}{row_parts[i + 1]:>7}{row_parts[i + 2]:>7}")
                    i += 3
                else:
                    break
            else:
                if i + 1 < len(row_parts):
                    pct_value = row_parts[i + 1]
                    if pct_value == "N/A":
                        formatted.append(f"{row_parts[i]:>10}{'N/A':>10}")
                    else:
                        formatted.append(f"{row_parts[i]:>10}{pct_value:>10}")
                    i += 2
                else:
                    break
            col_count += 1

        return "".join(formatted)

    def _calculate_table_width(self, columns):
        """Calculate total width needed for the table"""
        return 12 + (len(columns) + 1) * 20

    def _format_metadata(self):
        """Format the metadata section"""
        lines = []

        lines.append(f"n_Data                  {round(self.n_original)}")
        lines.append(f"n_Analysis              {round(self.n_analysis)}")

        weight_text = "Weighted" if self.is_weighted else "Not weighted"
        lines.append(f"Weight                  {weight_text}")

        lines.append(f"SE Method               {self.var_est_method}")

        if self.n_iterations is not None and self.node_counts:
            lines.append("")
            lines.append("- Resample Summary -")
            lines.append(f"n_Iteration     {self.n_iterations}")
            n_dropped = self.n_iterations - len(self.node_counts)
            lines.append(f"n_Dropped       {n_dropped}")
            lines.append("n_Resample      Mean    SD")

            node_sd = round(np.std(self.node_counts), 2) if self.node_counts else 'NA'
            lines.append(f"                {self.mean_nodes:.1f}   {node_sd}")
            lines.append("                Min     1Q      Med     3Q      Max")
            lines.append(
                f"                 {self.min_nodes}     {self.q1_nodes}     {self.median_nodes}     {self.q3_nodes}     {self.max_nodes}")

        return lines

    def _format_total_row(self, row_parts):
        """Format the TOTAL row for the two-way table"""
        formatted = []
        formatted.append(f"{row_parts[0]:>12}")

        i = 1
        col_count = 0
        num_data_cols = len(self.prop_table.columns)

        while i < len(row_parts):
            if col_count < num_data_cols:
                if i + 2 < len(row_parts):
                    pct_value = row_parts[i + 1]
                    if pct_value == "N/A":
                        formatted.append(f"{row_parts[i]:>6}{'N/A':>7}{'':>7}")
                    else:
                        formatted.append(f"{row_parts[i]:>6}{pct_value:>7}{'':>7}")
                    i += 3
                else:
                    break
            else:
                if i + 1 < len(row_parts):
                    formatted.append(f"{row_parts[i]:>10}{row_parts[i + 1]:>10}")
                    i += 2
                else:
                    break
            col_count += 1

        return "".join(formatted)


def RDStable(x, y=None, data=None, weight=None, var_est=None, resample_n=None, margins=3, n_cores=None,
             return_bootstrap_tables=False, return_node_counts=False):
    """
    Estimating one and two-way tables with respondent driven sampling sample data

    One-way tables are constructed by specifying a categorical variable for x argument only.
    Two-way tables are constructed by specifying two categorical variables for x and y arguments.
    Standard errors of proportions are calculated using naive or resampling approaches from 'RDSboot'

    Parameters:
    -----------
    x : str
        Column name; For a 1-way table, specify one categorical variable.
        By default the function returns a 1-way table.
    y : str, optional
        Column name; Optional, for 2-way tables specify the second categorical
        variable of interest. Default is None.
    data : pandas.DataFrame
        The output DataFrame from RDSdata
    weight : str, optional
        Name of the weight variable.
        User specified weight variable for a weighted analysis.
        When set to NULL, the function performs an unweighted analysis.
    var_est : str, optional
        One of the bootstrap types or the delta (naive) method.
        By default the function calculates naive standard errors.
        Variance estimation options include 'naive' or bootstrap methods: 'chain', 'tree_uni', 'tree_bi'
    resample_n : int, optional
        Specifies the number of resample iterations.
        Note that this argument is None when var_est = 'naive'.
        Required for bootstrap methods, default 300
    margins : int, optional
        For two-way tables: 1=row proportions, 2=column proportions, 3=cell proportions (default)
    n_cores : int, optional
        Number of CPU cores to use for parallel bootstrap processing.
        If specified, uses optimized parallel bootstrap. If None, uses
        standard sequential bootstrap.
    return_bootstrap_tables : bool, optional
        If True, return bootstrap table estimates along with main results (only for bootstrap methods)
    return_node_counts : bool, optional
        If True, return sample size per iteration along with main results (only for bootstrap methods)

    Returns:
    --------
    RDSTableResult or tuple
        An RDSTableResult object containing the following elements:

        formula
            Formula; Variable(s) used for the estimation

        results
            DataFrame or tables; Weighted or unweighted proportions (prop_table) and
            their standard errors (se_table)

        additional_info
            Information about the estimation:
            (1) SE method: variance estimation method
            (2) Weight: indicator of whether weighted analysis was used
            (3) n_Data: total number of observations in the input data
            (4) n_Analysis: number of observations used in the analysis
                (after NA removal on the table variable(s))
            (5) n_Iteration: number of resampling iterations (if SE method is not 'naive')
            (6) n_Dropped: number of bootstrap iterations skipped due to errors
                (if SE method is not 'naive')


        resample_summary
            Descriptive summary of resamples if var_est is not 'naive': mean, SD,
            min, quartiles, and max of resample sizes

        resample_estimates
            Proportions calculated for each resampling iteration if var_est is not 'naive'

        When return_bootstrap_tables=False and return_node_counts=False (default):
            Returns RDSTableResult object only

        When return_bootstrap_tables=True and return_node_counts=False:
            Returns (RDSTableResult, bootstrap_tables_list)

        When return_bootstrap_tables=False and return_node_counts=True:
            Returns (RDSTableResult, node_counts_list)

        When return_bootstrap_tables=True and return_node_counts=True:
            Returns (RDSTableResult, bootstrap_tables_list, node_counts_list)

    Notes
    -----
    The RDSTableResult object is a custom class that:
    - Displays formatted output when printed
    - Contains proportions and standard errors from contingency table analysis
    - Uses actual unweighted counts for cell counts regardless of weighting
    - Weights only affect standard error calculations

    The three resampling methods each keep the number of seeds in a given resample consistent with the number of seeds in the original sample ( s ).

    ‘chain’ selects ( s ) seeds using SRSWR from all seeds in the original sample and then all nodes in the chains created by each of the resampled seeds are retained.

    In the ‘tree_uni’ method, ( s ) seeds are selected using Simple Random Sampling with Replacement (SRSWR) from all seeds. For each selected seed, this method (A) checks its recruit counts, (B) selects SRSWR of the recruits counts from all recruits identified in (A), and (C) for each sampled recruit, this method repeats Steps A and B. (D) Steps A, B, and C continue until reaching the last wave of each chain.

    ‘tree_bi’ selects ( s ) nodes from the recruitment chains using SRSWR. For each selected node, it (A) checks its connected nodes (i.e., both recruiters and recruits) and their count, (B) from all connected nodes identified in (A), performs SRSWR of the same node count, and (C) for each selected node, performs steps A and B, but does not resample already resampled nodes. (D) Steps A, B, and C are repeated until the end of the chain.


    Examples
    --------
    # Preprocess data with RDSdata function
    from RDSTools import load_toy_data

    data = load_toy_data()
    rds_data = RDSdata(data = data,
                      unique_id = "ID",
                      redeemed_coupon = "CouponR",
                       issued_coupons = ["Coupon1",
                                        "Coupon2",
                                        "Coupon3"],
                      degree = "Degree")

    # Calculate RDStable using data preprocessed by RDSdata
    # One-way table
    out = RDStable(x="Sex", data=rds_data, weight='DEGREE',
                   var_est='chain',
                   resample_n=100)
    print(out)

    # Two-way table
    out = RDStable(x="Sex", y="Race", data=rds_data, weight='DEGREE',
                   var_est='chain',
                   resample_n=100)
    print(out)
    """

    if n_cores is not None:
        if not isinstance(n_cores, int) or n_cores < 1:
            raise ValueError("n_cores must be a positive integer")

    # Create formula string for display purposes
    if y is None:
        formula_str = x
        variables = [x]
    else:
        formula_str = f"{x}+{y}"
        variables = [x, y]

    if len(variables) > 2:
        raise ValueError('The function supports only 1 and 2-way tables')

    if var_est is None:
        var_est = "naive"

    resample_methods = ["chain", "tree_uni", "tree_bi"]

    if resample_n is not None and var_est not in resample_methods:
        raise ValueError("resample_n should only be used with bootstrap methods.")

    if resample_n is None and var_est in resample_methods:
        resample_n = 300

    # One-way table
    if len(variables) == 1:
        if var_est == "naive":
            result = compute_naive_one_way(variables[0], data, weight, formula_str)
            if return_bootstrap_tables:
                if return_node_counts:
                    return result, [], []
                return result, []
            if return_node_counts:
                return result, []
            return result
        else:
            return compute_bootstrap_one_way(variables[0], data, weight, var_est, resample_n, n_cores,
                                             formula_str, return_bootstrap_tables, return_node_counts)

    # Two-way table
    else:
        if var_est == "naive":
            result = compute_naive_two_way(variables[0], variables[1], data, weight, margins, formula_str)
            if return_bootstrap_tables:
                if return_node_counts:
                    return result, [], []
                return result, []
            if return_node_counts:
                return result, []
            return result
        else:
            return compute_bootstrap_two_way(variables[0], variables[1], data, weight, var_est, resample_n, margins,
                                             n_cores, formula_str, return_bootstrap_tables, return_node_counts)


# Helper functions for one-way tables
def compute_naive_one_way(variable, data, weight, x):
    """Compute proportions and SEs for a one-way table using the naive (delta) method.

    Raw counts ("n") are always the unweighted category counts. Proportions are
    unweighted (count / n) when weight is None, and weighted
    (sum of weights in category / total weight) when a weight column is given.
    The weight also enters the SE calculation."""

    # Raw counts are ALWAYS unweighted (this is what gets displayed as "n")
    counts = data[variable].value_counts()
    n_analysis = data[variable].dropna().shape[0]

    if weight is None:
        # Unweighted proportions = count / n
        proportions = counts / n_analysis
        # Mirrors R naive_unw_one_var_est: sqrt(p*(1-p)/(n-1))
        se = np.sqrt(proportions * (1 - proportions) / (n_analysis - 1))
    else:
        # Weighted proportions = sum(weights in category) / sum(all weights)
        # Mirrors R: colSums(dummy * w) / sum(colSums(dummy * w))
        wsum = data.groupby(variable)[weight].sum().reindex(counts.index)
        proportions = wsum / wsum.sum()

        # Weighted SE, using the WEIGHTED proportion as p
        # Mirrors R: sqrt( sum(w^2 * (indicator - p)^2) / sum(w)^2 )
        se = pd.Series(index=proportions.index, dtype=float)
        total_weight = data[weight].sum()
        for val in proportions.index:
            mask = (data[variable] == val).astype(int)
            p_i = proportions[val]
            weights = data[weight] / total_weight
            se[val] = np.sqrt(np.sum(weights ** 2 * (mask - p_i) ** 2))

    # Create results DataFrame
    results_df = pd.DataFrame({
        'Counts': counts,
        'Proportions': proportions,
        'SE': se
    })

    return RDSTableResult(
        results=results_df,
        formula=x,
        n_original=len(data),
        n_analysis=n_analysis,
        is_weighted=(weight is not None),
        var_est_method='naive',
    )


def compute_bootstrap_one_way(variable, data, weight, var_est, resample_n, n_cores, x,
                              return_bootstrap_tables=False, return_node_counts=False):
    """Compute proportions and SEs for a one-way table using bootstrap methods.

    Raw counts ("n") are always the unweighted category counts. The point-estimate
    proportions and each resample's proportions are unweighted when weight is None
    and weighted (sum of weights / total weight) when a weight column is given.
    SEs are the sample standard deviation (ddof=1) across resamples."""

    # STEP 1: Point-estimate proportions from the ORIGINAL data.
    # Counts stay unweighted; proportions are weighted iff a weight is given.
    original_counts = data[variable].value_counts()
    n_analysis = data[variable].dropna().shape[0]
    if weight is None:
        proportions = original_counts / n_analysis
    else:
        wsum = data.groupby(variable)[weight].sum().reindex(original_counts.index)
        proportions = wsum / wsum.sum()

    # STEP 2: Generate bootstrap samples
    if n_cores is not None:
        boot_results = RDSBootOptimizedParallel(
            data=data,
            respondent_id_col='ID',
            seed_id_col='S_ID',
            seed_col='SEED',
            recruiter_id_col='R_ID',
            type=var_est,
            resample_n=resample_n,
            n_cores=n_cores
        )
    else:
        boot_results = RDSboot(
            data=data,
            respondent_id_col='ID',
            seed_id_col='S_ID',
            seed_col='SEED',
            recruiter_id_col='R_ID',
            type=var_est,
            resample_n=resample_n
        )

    merged = pd.merge(data, boot_results, on='ID')

    # STEP 3: Compute bootstrap estimates
    bootstrap_props = []
    node_counts = []

    for i in range(1, resample_n + 1):
        try:
            sample = merged[merged['RESAMPLE.N'] == i]

            # Proportions per resample: weighted iff a weight is given.
            # Mirrors R: xtabs(weight ~ var, resample) / sum(...)
            if len(sample) > 0:
                if weight is None:
                    counts = sample[variable].value_counts()
                    props = counts / len(sample)
                else:
                    wsum = sample.groupby(variable)[weight].sum()
                    props = wsum / wsum.sum()
            else:
                props = pd.Series(dtype=float)

            props = props.reindex(proportions.index, fill_value=0)
            bootstrap_props.append(props)
            node_counts.append(len(sample))
        except Exception as e:
            # Skip this bootstrap sample if there's an error
            print(f"Error in bootstrap sample {i}: {str(e)}")
            continue

    # STEP 4: Calculate SEs from bootstrap distribution
    se = pd.Series(index=proportions.index)
    for val in proportions.index:
        values = [float(p[val]) for p in bootstrap_props if pd.notna(p[val])]
        if len(values) > 1:
            # Mirrors R sd(): sample standard deviation (ddof=1)
            se[val] = np.std(values, ddof=1)
        else:
            se[val] = 0.0

    # Create results DataFrame using ORIGINAL unweighted data
    results_df = pd.DataFrame({
        'Counts': original_counts,
        'Proportions': proportions,
        'SE': se
    })

    result = RDSTableResult(
        results=results_df,
        formula=x,
        n_original=len(data),
        n_analysis=n_analysis,
        is_weighted=(weight is not None),
        var_est_method=var_est,
        bootstrap_tables=bootstrap_props,
        node_counts=node_counts,
        n_iterations=resample_n,
    )

    if return_bootstrap_tables:
        if return_node_counts:
            return result, bootstrap_props, node_counts
        return result, bootstrap_props
    if return_node_counts:
        return result, node_counts
    return result


# Helper functions for two-way tables
def compute_naive_two_way(var1, var2, data, weight, margins, x):
    """Compute proportions and SEs for a two-way table using the naive (delta) method.

    Cell counts are always the unweighted cross-tabulation. Proportions follow
    `margins` (1=row, 2=column, 3=cell): unweighted when weight is None, and
    weighted (built from summed weights) when a weight column is given.
    The weight also enters the SE calculation."""

    # UNWEIGHTED cross-tabulation -> always used for the displayed "n" counts
    cross_tab = pd.crosstab(data[var1], data[var2])

    # Base table for PROPORTIONS: unweighted counts, or summed weights if weighted
    if weight is None:
        base = cross_tab
    else:
        base = pd.crosstab(data[var1], data[var2], values=data[weight], aggfunc='sum')
        base = base.reindex(index=cross_tab.index, columns=cross_tab.columns).fillna(0)

    # Calculate proportions based on margins
    if margins == 3:  # Cell proportions
        prop_table = base / base.sum().sum()
    elif margins == 1:  # Row proportions
        prop_table = base.div(base.sum(axis=1), axis=0)
    elif margins == 2:  # Column proportions
        prop_table = base.div(base.sum(axis=0), axis=1)

    # Calculate SEs (n excludes rows where either var1 or var2 is NA)
    n = data[[var1, var2]].dropna().shape[0]
    se_table = pd.DataFrame(0.0, index=prop_table.index, columns=prop_table.columns)

    if weight is None:
        # Unweighted SEs. Mirrors R naive_unw_two_var_est: the denominator is the
        # GLOBAL (n-1) for every margin, using the appropriate margin's proportion p.
        for i in prop_table.index:
            for j in prop_table.columns:
                p = prop_table.loc[i, j]
                se_table.loc[i, j] = np.sqrt(p * (1 - p) / (n - 1))
    else:
        # Weighted SEs
        total_weight = data[weight].sum()
        indicators = {}

        for i in prop_table.index:
            for j in prop_table.columns:
                indicator = ((data[var1] == i) & (data[var2] == j)).astype(int)
                indicators[(i, j)] = indicator

        for i in prop_table.index:
            for j in prop_table.columns:
                p = prop_table.loc[i, j]
                indicator = indicators[(i, j)]

                if margins == 3:
                    weights = data[weight] / total_weight
                    se = np.sqrt(np.sum(weights ** 2 * (indicator - p) ** 2))
                elif margins == 1:
                    row_data = data[data[var1] == i]
                    row_weight = row_data[weight].sum()
                    weights = row_data[weight] / row_weight
                    indicator_row = indicator[data[var1] == i]
                    se = np.sqrt(np.sum(weights ** 2 * (indicator_row - p) ** 2))
                elif margins == 2:
                    col_data = data[data[var2] == j]
                    col_weight = col_data[weight].sum()
                    weights = col_data[weight] / col_weight
                    indicator_col = indicator[data[var2] == j]
                    se = np.sqrt(np.sum(weights ** 2 * (indicator_col - p) ** 2))

                se_table.loc[i, j] = se

    return RDSTableResult(
        prop_table=prop_table,
        se_table=se_table,
        formula=x,
        n_original=len(data),
        n_analysis=n,
        is_weighted=(weight is not None),
        var_est_method='naive',
        margins=margins,
        cross_tab=cross_tab
    )


def compute_bootstrap_two_way(var1, var2, data, weight, var_est, resample_n, margins, n_cores, x,
                              return_bootstrap_tables=False, return_node_counts=False):
    """Compute proportions and SEs for a two-way table using bootstrap methods.

    Cell counts are always the unweighted cross-tabulation. The point-estimate
    proportions and each resample's proportions follow `margins` (1=row, 2=column,
    3=cell): unweighted when weight is None and weighted (built from summed weights)
    when a weight column is given. SEs are the sample standard deviation (ddof=1)
    across resamples."""

    # STEP 1: Point estimate. Counts (original_cross_tab) are always unweighted;
    # proportions are weighted iff a weight is given.
    original_cross_tab = pd.crosstab(data[var1], data[var2])
    n_analysis = data[[var1, var2]].dropna().shape[0]

    if weight is None:
        base = original_cross_tab
    else:
        base = pd.crosstab(data[var1], data[var2], values=data[weight], aggfunc='sum')
        base = base.reindex(index=original_cross_tab.index,
                            columns=original_cross_tab.columns).fillna(0)

    if margins == 3:
        prop_table = base / base.sum().sum()
    elif margins == 1:
        prop_table = base.div(base.sum(axis=1), axis=0)
    elif margins == 2:
        prop_table = base.div(base.sum(axis=0), axis=1)

    # STEP 2: Generate bootstrap samples
    if n_cores is not None:
        boot_results = RDSBootOptimizedParallel(
            data=data,
            respondent_id_col='ID',
            seed_id_col='S_ID',
            seed_col='SEED',
            recruiter_id_col='R_ID',
            type=var_est,
            resample_n=resample_n,
            n_cores=n_cores
        )
    else:
        boot_results = RDSboot(
            data=data,
            respondent_id_col='ID',
            seed_id_col='S_ID',
            seed_col='SEED',
            recruiter_id_col='R_ID',
            type=var_est,
            resample_n=resample_n
        )

    merged = pd.merge(data, boot_results, on='ID')

    # STEP 3: Compute bootstrap estimates using UNWEIGHTED data
    bootstrap_tables = []
    node_counts = []

    for i in range(1, resample_n + 1):
        try:
            sample = merged[merged['RESAMPLE.N'] == i]

            if len(sample) == 0:
                sample_props = pd.DataFrame(0.0, index=prop_table.index, columns=prop_table.columns)
            else:
                # Base per resample: unweighted counts, or summed weights if weighted
                if weight is None:
                    sample_tab = pd.crosstab(sample[var1], sample[var2])
                else:
                    sample_tab = pd.crosstab(sample[var1], sample[var2],
                                             values=sample[weight], aggfunc='sum')
                sample_tab = sample_tab.reindex(index=original_cross_tab.index, columns=original_cross_tab.columns,
                                                fill_value=0)

                # Calculate proportions using same margins
                if margins == 3:
                    sample_props = sample_tab / sample_tab.sum().sum() if sample_tab.sum().sum() > 0 else pd.DataFrame(0.0,
                                                                                                                       index=prop_table.index,
                                                                                                                       columns=prop_table.columns)
                elif margins == 1:
                    sample_props = sample_tab.div(sample_tab.sum(axis=1), axis=0).fillna(0)
                elif margins == 2:
                    sample_props = sample_tab.div(sample_tab.sum(axis=0), axis=1).fillna(0)

            sample_props = sample_props.reindex(index=prop_table.index, columns=prop_table.columns, fill_value=0)
            bootstrap_tables.append(sample_props)
            node_counts.append(len(sample))
        except Exception as e:
            # Skip this bootstrap sample if there's an error
            print(f"Error in bootstrap sample {i}: {str(e)}")
            continue

    # STEP 4: Calculate SEs from bootstrap distribution
    se_table = pd.DataFrame(0.0, index=prop_table.index, columns=prop_table.columns)

    for i in prop_table.index:
        for j in prop_table.columns:
            values = [float(tab.loc[i, j]) for tab in bootstrap_tables if pd.notna(tab.loc[i, j])]
            if len(values) > 1:
                # Mirrors R sd(): sample standard deviation (ddof=1)
                se_table.loc[i, j] = np.std(values, ddof=1)
            else:
                se_table.loc[i, j] = 0.0

    result = RDSTableResult(
        prop_table=prop_table,
        se_table=se_table,
        formula=x,
        n_original=len(data),
        n_analysis=n_analysis,
        is_weighted=(weight is not None),
        var_est_method=var_est,
        bootstrap_tables=bootstrap_tables,
        node_counts=node_counts,
        n_iterations=resample_n,
        margins=margins,
        cross_tab=original_cross_tab
    )

    if return_bootstrap_tables:
        if return_node_counts:
            return result, bootstrap_tables, node_counts
        return result, bootstrap_tables
    if return_node_counts:
        return result, node_counts
    return result