Data Processing
===============

This function processes RDS survey data by reconstructing recruitment chains, calculating wave numbers, identifying seeds, and imputing missing degree values. It tracks how participants recruited one another through coupon redemption. Use 'RDSdata' before applying any estimation or plotting functions from the RDSTools package.

Usage
-----

.. code-block:: python

    RDSdata(data, unique_id, redeemed_coupon, issued_coupons, degree, zero_degree="hotdeck", NA_degree="hotdeck")

Arguments
---------

**data**
    pandas.DataFrame. Should contain an ID variable for sample case, corresponding redeemed coupon code, and issued coupon code.

**unique_id**
    str. Column name; Respondent ID.

**redeemed_coupon**
    str. Column name; Coupon code redeemed by respondents when participating in the study.

**issued_coupons**
    list of str. Column names; A set of coupon codes issued to respondents (i.e., coupons given to respondents to recruit their peers).

**degree**
    str. Column name; Degree (i.e., network size) reported by respondents.

**zero_degree**
    str, optional. Used to set the method for handling zero values in the 'degree' variable. Three available methods are: mean imputation, median imputation, and hotdeck imputation. The default is hotdeck.

**NA_degree**
    str, optional. Used to set the method for handling missing values in the 'degree' variable. Three available methods are: mean imputation, median imputation, and hotdeck imputation. The default is hotdeck.

Returns
-------

**pandas.DataFrame**
    A data frame with all original variables, some renamed, and new RDS-related information:

    * **ID** (str): Renamed unique_id
    * **R_CP** (str): Renamed redeemed coupon ID
    * **T_CP1 - T_CPn** (str): Renamed issued_coupons
    * **DEGREE** (original type): Original degree variable
    * **DEGREE_IMP** (float): Degree variable with missing 0 and/or missing values treated
    * **WEIGHT** (float): Weight variable calculated as 1/DEGREE_IMP
    * **WAVE** (int): Indicates the wave a node was introduced into the data. The value of Seed is 0
    * **S_ID** (str): Indicates the ID of the seed corresponding to the node. For seeds, the value is the same as the value of ID
    * **R_ID** (str): Indicates the ID of the recruiter node. For seeds, the value is NA because there is no recruiter for seeds among respondents
    * **SEED** (int): Values are only 0 and 1, they are used to indicate whether the node is seed or not. If it is seed, the value is 1, if not, it is 0
    * **CP_ISSUED** (int): The count of issued coupons to the respondent
    * **CP_USED** (int): The count of used coupons (i.e., coupons redeemed by recruits) among the issued coupons

Example
-------

.. code-block:: python

    from RDSTools import load_toy_data, RDSdata

    # Using the built-in toy dataset
    data = load_toy_data()

    rds_data = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree"
    )

    # With custom imputation methods
    rds_data = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
        zero_degree="median",
        NA_degree="mean"
    )
