import pandas as pd
import numpy as np
import warnings


def RDSdata(data, unique_id, redeemed_coupon, issued_coupons, degree, zero_degree="hotdeck", NA_degree="hotdeck"):
    """
    Processing respondent-driven sampling data (RDS)

    This function processes RDS survey data by reconstructing recruitment chains, calculating wave numbers, identifying
    seeds, and imputing missing degree values. It tracks how participants recruited one another through coupon redemption.
    Use 'RDSdata' before applying any estimation or plotting functions from the RDSTools package

    Parameters
    ----------
    data : pandas.DataFrame
        Should contain an ID variable for sample case, corresponding redeemed coupon code, and issued coupon code.
    unique_id : str
        The column name of the column with respondent IDs.
    redeemed_coupon : str
        The column name of the column with coupon codes redeemed by respondents when participating in the study.
    issued_coupons : list of str
        The column name of the column with coupon codes issued to respondents (i.e., coupons given to respondents to recruit their peers). If multiple coupons are issued, list all coupon code variables.
    degree : str
        The column name of the column with degree (i.e., network size) reported by respondents.
    zero_degree : str, optional
        Used to set the method for handling zero values in the 'degree' variable. Three available methods are: mean imputation, median imputation, and hotdeck imputation. The default is hotdeck.
    NA_degree : str, optional
        Used to set the method for handling missing values in the 'degree' variable. Three available methods are: mean imputation, median imputation, and hotdeck imputation. The default is hotdeck


    Returns
    -------
    pandas.DataFrame
        A data frame with all original variables, some renamed, and new RDS-related information:

        ID : str
            Renamed unique_id
        R_CP : str
            Renamed redeemed coupon ID
        T_CP1 - T_CPn : str
            Renamed issued_coupon
        DEGREE : original type
            Original degree variable
        DEGREE_IMP : float
            Degree variable with missing 0 and/or missing values treated.
        WEIGHT : float
            Weight variable calculated as 1/DEGREE_IMP
        WAVE : int
            Indicates the wave a node was introduced into the data. The value of Seed is 0
        S_ID : str
            Indicates the ID of the seed corresponding to the node. For seeds, the value is the same as the value of ID.
        R_ID : str
            Indicates the ID of the recruiter node. For seeds, the value is NA because there is no recruiter for seeds among respondents.
        SEED : int
            Values are only 0 and 1, they are used to indicate whether the node is seed or not. If it is seed, the value is 1, if not, it is 0.
        CP_ISSUED : int
            The count of issued coupons to the respondent
        CP_USED  : int
            The count of used coupons (i.e., coupons redeemed by recruits) among the issued coupons.

    Examples
    --------
    # Using the built-in toy dataset
    from RDSTools import load_toy_data

    data = load_toy_data()
    rds_data = RDSdata(data = data,
                       unique_id = "ID",
                       redeemed_coupon = "CouponR",
                       issued_coupons = ["Coupon1","Coupon2","Coupon3"],
                       degree = "Degree")
    """
    # ---- 1. Data Preprocessing ----
    # Treat blank / "NA"-style strings as missing. The FutureWarning silenced here
    # is pandas' notice that replace() will stop downcasting; types are restored
    # explicitly below instead.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        data = data.replace({
            "": pd.NA,
            "<NA>": pd.NA,
            "NA": pd.NA,
            "N/A": pd.NA
        })

    # Restore numeric types. A numeric column that held blanks or "NA" strings is
    # left as object dtype by the replacement (infer_objects() does not convert an
    # object column containing pd.NA). Downstream functions would then treat it as
    # categorical -- e.g. RDSmean would report one "mean" per distinct value. So
    # convert any text column whose non-missing values are all numeric, as R's
    # read.csv would.
    #
    # Left as they are: columns with any non-numeric text; columns holding codes
    # with leading zeros (e.g. Census / FIPS codes such as "00001001" or ZIP
    # "02134"), where conversion would destroy the code; and the ID, coupon and
    # degree inputs, which are handled explicitly below.
    _id_inputs = {unique_id, redeemed_coupon, degree, *issued_coupons}
    _leading_zero = r"^\s*[+-]?0\d"
    for _col in data.columns:
        if _col in _id_inputs or not (pd.api.types.is_object_dtype(data[_col])
                                      or pd.api.types.is_string_dtype(data[_col])):
            continue
        _values = data[_col].dropna()
        _text = _values[_values.map(lambda v: isinstance(v, str))]
        if _text.str.contains(_leading_zero, regex=True).any():
            continue  # identifier-style codes: keep as text
        _converted = pd.to_numeric(data[_col], errors="coerce")
        if _converted.notna().sum() == _values.size:
            data[_col] = _converted

    if data[unique_id].isna().any():
        raise ValueError(
            f"Function operation has been interrupted. "
            f"Please make sure there are no missing values in '{unique_id}' before trying again."
        )

    columns = [unique_id, redeemed_coupon] + issued_coupons + [degree]
    df_main = data[columns].copy()
    df_main = df_main.astype("string")

    issued_coupons_columns = [f"T_CP{i + 1}" for i in range(len(issued_coupons))]
    df_main.columns = ["ID", "R_CP"] + issued_coupons_columns + ["DEGREE"]

    # The degree column is intentionally kept out of the drop list so the
    # original-named degree column is preserved in the output alongside the
    # generated DEGREE / DEGREE_IMP columns. Unlike the ID
    # and coupon inputs -- which are identifiers renamed losslessly to ID / R_CP
    # / T_CP* -- degree is a substantive numeric measurement a user may want as
    # an analysis variable (e.g. a regression outcome), so it must remain
    # reachable under its original name. It is preserved from `data` (not the
    # stringified df_main) so it keeps its native numeric dtype.
    cols_to_drop = [unique_id, redeemed_coupon] + issued_coupons

    # Guard against name collisions: any column already present in the input
    # that shares a name RDSdata generates would produce a duplicate column
    # after the concat below, silently breaking downstream `data[x]` lookups
    # (they would return a DataFrame instead of a Series). The columns passed as
    # arguments are dropped and so cannot collide; we only check what survives.
    generated_names = set(df_main.columns) | {
        "R_ID", "SEED", "WAVE", "S_ID", "CP_ISSUED", "CP_USED",
        "DEGREE_IMP", "WEIGHT",
    }
    surviving_columns = data.drop(columns=cols_to_drop, errors="ignore").columns
    collisions = [c for c in surviving_columns if c in generated_names]
    if collisions:
        raise ValueError(
            f"Input data contains column(s) {collisions} that conflict with "
            f"columns RDSdata creates. You have either already run RDSdata on "
            f"this data, or these column(s) must be renamed before running "
            f"RDSdata."
        )

    unmodified_columns = data.drop(columns=cols_to_drop, errors='ignore').copy()
    df_final = pd.concat([df_main, unmodified_columns], axis=1)

    # ---- 2. Add R_ID and SEED Columns ----
    coupon_columns = [col for col in df_final.columns if col.startswith("T_CP")]
    issued_coupons = df_final[coupon_columns].stack().dropna().unique()

    def find_recruiter(row):
        coupon_r = row["R_CP"]
        if pd.isna(coupon_r) or coupon_r not in issued_coupons:
            return pd.NA
        recruiter_mask = (df_final[coupon_columns] == coupon_r).any(axis=1)
        recruiter_row = df_final[recruiter_mask]
        if len(recruiter_row) == 1:
            return recruiter_row["ID"].iloc[0]
        else:
            return pd.NA

    df_final["R_ID"] = df_final.apply(find_recruiter, axis=1)
    df_final["SEED"] = df_final["R_ID"].isna().astype(int)

    # ---- 3. Calculate WAVE Column ----RDSdata
    df_final["WAVE"] = pd.NA
    df_final.loc[df_final["SEED"] == 1, "WAVE"] = 0

    current_wave = 0
    while df_final["WAVE"].isna().any():
        nodes_in_current_wave = df_final.loc[df_final["WAVE"] == current_wave, "ID"].tolist()
        if not nodes_in_current_wave:
            break
        df_final.loc[df_final["R_ID"].isin(nodes_in_current_wave) & df_final["WAVE"].isna(), "WAVE"] = current_wave + 1
        current_wave += 1

    # ---- 4. Assign S_ID Column ----
    df_final["S_ID"] = df_final["ID"].where(df_final["SEED"] == 1, pd.NA)

    while df_final["S_ID"].isna().any():
        df_final["S_ID"] = df_final["S_ID"].combine_first(
            df_final["R_ID"].map(df_final.set_index("ID")["S_ID"])
        )

    # ---- 5. Calculate Coupon Statistics Columns ----
    df_final["CP_ISSUED"] = df_final[coupon_columns].notna().sum(axis=1)
    used_coupons = set(df_final["R_CP"].dropna())

    def count_used_coupons(row):
        return sum(coupon in used_coupons for coupon in row[coupon_columns] if pd.notna(coupon))

    df_final["CP_USED"] = df_final.apply(count_used_coupons, axis=1)

    # ---- 6. Impute DEGREE Column ----
    if "DEGREE" not in df_final.columns:
        raise ValueError("Must have 'DEGREE' column")

    df_final["_DEGREE_ORIGINAL"] = df_final["DEGREE"]

    na_indices = df_final.index[df_final["DEGREE"].isna()].tolist()
    df_final["DEGREE"] = pd.to_numeric(df_final["DEGREE"], errors="coerce")
    zero_indices = df_final.index[df_final["DEGREE"] == 0].tolist()

    valid_indices = df_final.index.difference(na_indices + zero_indices).tolist()
    valid_values = df_final.loc[valid_indices, "DEGREE"]

    def get_imputation_values(method, values, size):
        if method == "mean":
            return [values.mean()] * size
        elif method == "median":
            return [values.median()] * size
        elif method == "hotdeck":
            return np.random.choice(values, size=size, replace=True)
        else:
            raise ValueError(f"Sorry, can not support your method: {method}")

    if zero_indices:
        zero_imputation_values = get_imputation_values(zero_degree, valid_values, len(zero_indices))
        df_final.loc[zero_indices, "DEGREE"] = zero_imputation_values

    if na_indices:
        na_imputation_values = get_imputation_values(NA_degree, valid_values, len(na_indices))
        df_final.loc[na_indices, "DEGREE"] = na_imputation_values

    # Create imputed degree column
    df_final["DEGREE_IMP"] = df_final["DEGREE"]
    df_final["WEIGHT"] = 1/df_final["DEGREE_IMP"]
    df_final["DEGREE"] = df_final["_DEGREE_ORIGINAL"]
    df_final.drop(columns=["_DEGREE_ORIGINAL"], inplace=True)

    return df_final