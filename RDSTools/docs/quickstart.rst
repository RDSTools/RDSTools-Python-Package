Quick Start
===========

This guide gets you started with RDS Tools in a few minutes, using the toy
dataset that ships with the package. For a full walkthrough with output, see
:doc:`examples`.

Basic Usage
-----------

Import the functions you need::

    from RDSTools import (
        load_toy_data, RDSdata, RDSmean, RDStable, RDSlm, RDSglm,
        RDSnetgraph, RDSmap, print_map_info,
    )

Load the data::

    # To use the toy data (recommended for testing):
    data = load_toy_data()

    # Or to use your own data:
    # import pandas as pd
    # data = pd.read_csv("your_survey_data.csv")

Process RDS Data
----------------

Process the raw survey data to reconstruct the recruitment chains. The
arguments name the columns that hold the respondent ID, the redeemed coupon,
the issued coupons and the reported degree::

    rds_data = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
    )

If you use your own data, replace these with your own column names.

Calculate Means
---------------

Calculate a weighted mean with bootstrap standard errors::

    mean_age = RDSmean(
        x="Age",
        data=rds_data,
        weight="WEIGHT",
        var_est="tree_uni",
        boot_n=100,
    )
    print(mean_age)

For faster processing, run the bootstrap in parallel::

    mean_age = RDSmean(
        x="Age",
        data=rds_data,
        weight="WEIGHT",
        var_est="tree_uni",
        boot_n=100,
        n_cores=4,  # use 4 CPU cores
    )

Create Tables
-------------

Estimate one-way and two-way tables for categorical variables::

    sex_table = RDStable(
        x="Sex",
        data=rds_data,
        var_est="tree_uni",
        boot_n=100,
    )
    print(sex_table)

    # Two-way table
    cross_table = RDStable(
        x="Sex",
        y="Race",
        data=rds_data,
        var_est="tree_uni",
        boot_n=100,
        margins=1,  # row proportions
    )
    print(cross_table)

Run Regression Models
---------------------

Fit linear (``RDSlm``) and logistic (``RDSglm``) regression models. ``RDSlm``
needs a numeric outcome and ``RDSglm`` a binary one; wrap categorical
predictors in ``C()``::

    # Linear regression (numeric outcome)
    model = RDSlm(
        formula="Outcome_cont ~ Age + C(Sex) + C(Race)",
        data=rds_data,
        weight="WEIGHT",
        var_est="tree_uni",
        boot_n=100,
    )
    print(model)

    # Logistic regression (binary outcome)
    logit_model = RDSglm(
        formula="Outcome_cat ~ Age + C(Sex)",
        data=rds_data,
        weight="WEIGHT",
        var_est="tree_uni",
        boot_n=100,
    )
    print(logit_model)

Network Visualization
---------------------

Draw recruitment chains for a few seeds and waves, colored by a categorical
variable::

    RDSnetgraph(
        data=rds_data,
        seed_ids=["1", "7", "13"],
        waves=[0, 1, 2, 3],
        layout="Spring",
        variable="Sex",
    )

Geographic Mapping
------------------

Create an interactive map of participant locations::

    # Check available seeds, waves and coordinates
    print_map_info(rds_data, lat_column="Latitude", lon_column="Longitude")

    map_obj = RDSmap(
        data=rds_data,
        lat="Latitude",
        long="Longitude",
        seed_ids=["1", "7", "13"],
        wave=[0, 1, 2, 3],
        output_file="participant_map.html",
        open_browser=True,
    )

The map is saved as an HTML file and opened in your web browser.

The examples here use ``boot_n=100`` so they run quickly. For real analyses,
use at least the default of 300 resamples.

