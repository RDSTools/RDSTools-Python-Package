Quick Start
===========

This guide will get you started with RDS Tools in just a few minutes.

Basic Usage
-----------

Import the necessary modules::

    from RDSTools import load_toy_data, RDSdata, RDSmean, RDStable, RDSlm, RDSglm, RDSnetgraph, RDSmap

Load your data::

    # To use toy data (recommended for testing):
    toy_data = load_toy_data()

    # Or to use your own data:
    import pandas as pd
    data = pd.read_csv("your_survey_data.csv")

Process RDS Data
----------------

Process your raw survey data to create the RDS network structure::

    rds_processed = RDSdata(
        data=data,
        unique_id="participant_id",
        redeemed_coupon="coupon_used",
        issued_coupons=["coupon1", "coupon2", "coupon3"],
        degree="network_size"
    )

Calculate Means
---------------

Calculate means with bootstrap resampling::

    mean_results = RDSmean(
        x='age',
        data=rds_processed,
        var_est='tree_uni',
        boot_n=1000
    )

For faster processing, use parallel bootstrap::

    mean_results = RDSmean(
        x='age',
        data=rds_processed,
        var_est='tree_uni',
        boot_n=1000,
        n_cores=4  # Use 4 cores for parallel processing
    )

Create Tables
-------------

Generate frequency tables for categorical variables::

    sex_table = RDStable(
        x='Sex',
        data=rds_processed,
        var_est='tree_uni',
        boot_n=1000
    )

    # Two-way table
    cross_table = RDStable(
        x='Sex',
        y='Race',
        data=rds_processed,
        var_est='tree_uni',
        boot_n=1000,
        margins=1  # row proportions
    )

Run Regression Models
---------------------

Fit linear (``RDSlm``) and logistic (``RDSglm``) regression models::

    # Linear regression
    model = RDSlm(
        formula='Income ~ Age + C(Sex) + C(Race)',
        data=rds_processed,
        var_est='tree_uni',
        boot_n=1000,
        n_cores=4
    )

    # Logistic regression (binary outcome)
    logit_model = RDSglm(
        formula='Employed ~ Age + C(Education)',
        data=rds_processed,
        var_est='tree_uni',
        boot_n=1000
    )

Network Visualization
---------------------

Create network graphs to visualize recruitment relationships::

    from RDSTools import RDSnetgraph

    # Basic network graph
    G = RDSnetgraph(
        data=rds_processed,
        seed_ids=['1', '2'],
        waves=[0, 1, 2, 3],
        layout='Spring'
    )

    # Color by demographic variable
    G = RDSnetgraph(
        data=rds_processed,
        seed_ids=['1', '2'],
        waves=[0, 1, 2],
        layout='Spring',
        variable='Sex'
    )

Geographic Mapping
------------------

Create interactive maps showing participant locations::

    from RDSTools import RDSmap, get_available_seeds, print_map_info

    # Check available data
    print_map_info(rds_processed)
    seeds = get_available_seeds(rds_processed)

    # Create interactive map
    map_obj = RDSmap(
        data=rds_processed,
        lat='Latitude',
        long='Longitude',
        seed_ids=seeds[:2],
        wave=[0, 1, 2, 3],
        output_file='participant_map.html',
        open_browser=True
    )

