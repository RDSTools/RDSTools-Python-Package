Examples
========

This page walks through a complete analysis of the toy dataset that ships with
RDS Tools, in the order the analysis is usually done: process the data, look at
resampling, estimate, then visualize. Each step builds on the one before it, so
the code blocks are meant to be run in order.

Bootstrap examples use small values of ``boot_n`` so they run quickly. For real
analyses, use more resamples (the default is 300; 1,000 or more is common).

.. contents:: On this page
   :local:
   :depth: 2

Setup
-----

.. code-block:: python

    import numpy as np
    import pandas as pd
    from RDSTools import (
        load_toy_data, RDSdata, RDSboot,
        RDSmean, RDStable, RDSlm, RDSglm,
        RDSnetgraph, RDSmap,
        get_available_seeds, get_available_waves, print_map_info,
    )

    data = load_toy_data()
    print(data.shape)
    print(data.columns.tolist())

The toy dataset has one row per respondent, with an ID, the coupon each
respondent redeemed (``CouponR``, missing for seeds), up to three issued coupons
(``Coupon1``-``Coupon3``), a self-reported network size (``Degree``), and a few
survey variables: ``Age``, ``Sex`` (F/M), ``Race`` (coded 1-3), a continuous
outcome ``Outcome_cont``, a binary outcome ``Outcome_cat`` (0/1), and
``Latitude``/``Longitude``. It has 251 respondents and 10 seeds.

Data Processing
---------------

Process the raw data with ``RDSdata``. This reconstructs the recruitment chains
from the coupon codes and adds the variables that every other function needs.

.. code-block:: python

    rds_data = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
    )

    print(rds_data.head())
    print(rds_data.dtypes)

Note the new columns: ``WAVE`` (seeds are wave 0), ``S_ID`` (the seed at the
top of each respondent's chain), ``R_ID`` (the recruiter; missing for seeds),
``SEED`` (1 for seeds, 0 otherwise), ``CP_ISSUED``, ``CP_USED``, ``DEGREE_IMP``
and ``WEIGHT``.

A quick check of the recruitment structure:

.. code-block:: python

    print(f"Seeds: {rds_data['SEED'].sum()}")
    print(f"Max wave: {rds_data['WAVE'].max()}")
    print(rds_data['WAVE'].value_counts().sort_index())

Missing IDs
~~~~~~~~~~~

The ID column must not contain missing values. If it does, ``RDSdata`` stops
with an error rather than guessing:

.. code-block:: python

    bad = data.copy()
    bad.loc[0, "ID"] = np.nan

    RDSdata(
        data=bad,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
    )  # raises an error

Degree imputation
~~~~~~~~~~~~~~~~~

Zero and missing degree values are imputed, by hotdeck by default. Choose a
different method for each with ``zero_degree`` and ``NA_degree``, then compare
the imputed values against the original:

.. code-block:: python

    rds_mean_imp = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
        zero_degree="mean",
        NA_degree="mean",
    )

    print(rds_mean_imp["Degree"].describe())
    print(rds_mean_imp["DEGREE_IMP"].describe())

Following one recruitment chain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To see how the new variables describe a chain, take a single seed and compare
the drawing with the rows behind it:

.. code-block:: python

    RDSnetgraph(
        data=rds_data,
        seed_ids=["13"],
        waves=get_available_waves(rds_data),
        layout="Tree",
    )

.. image:: _static/netgraph_seed13_tree.png
   :alt: Recruitment tree for seed 13
   :width: 100%

.. code-block:: python

    chain = rds_data[rds_data["S_ID"] == "13"].sort_values("WAVE")
    print(chain[["ID", "R_ID", "S_ID", "WAVE", "SEED", "CP_ISSUED", "CP_USED"]])

Each row's ``R_ID`` is the node one level above it in the tree, and ``WAVE``
counts the steps from the seed.

Sampling Variance
-----------------

The estimation functions run the bootstrap for you, but ``RDSboot`` lets you
draw resamples directly. It returns only the resampled IDs and a resample
number (``BOOT_N``); merge the result with ``rds_data`` to get the other
variables. Respondents are sampled with replacement, so IDs can repeat.

All three methods keep the number of seeds equal to the number in the original
sample, while the number of recruits varies. Drawing a single resample
(``boot_n=1``) with each method makes this easy to check.

.. code-block:: python

    n_seeds = rds_data["SEED"].sum()
    print(f"Seeds in original sample: {n_seeds}")

    for method in ["tree_uni", "tree_bi", "chain"]:
        boot = RDSboot(
            data=rds_data,
            respondent_id="ID",
            seed_id="S_ID",
            seed="SEED",
            recruiter_id="R_ID",
            type=method,
            boot_n=1,
        )
        resample = boot.merge(rds_data, on="ID")
        print(f"{method:>9}: {len(resample)} respondents, "
              f"{resample['SEED'].sum()} seeds")

See :doc:`sampling_variance` for how each method selects nodes. For many
resamples, ``RDSBootOptimizedParallel`` takes the same arguments plus
``n_cores``.

Estimation
----------

All four estimation functions take the output of ``RDSdata``. They share the
same options for weighting (``weight``), variance estimation (``var_est``) and
number of resamples (``boot_n``).

Means
~~~~~

Start with an unweighted mean and naive (delta-method) standard errors:

.. code-block:: python

    print(RDSmean(x="Age", data=rds_data, var_est="naive"))

Besides the estimate and its standard error, the output reports the number of
rows in the data (``Data_n``), the number used after removing missing values
(``Analysis_n``), whether weights were used, and the variance method.

For a weighted analysis, pass a weight column. ``WEIGHT`` is the inverse of
the imputed degree created by ``RDSdata``:

.. code-block:: python

    print(RDSmean(x="Age", data=rds_data, weight="WEIGHT"))

With a bootstrap method, the output adds the number of resamples
(``Iteration_n``) and a summary of the resample sizes:

.. code-block:: python

    print(RDSmean(
        x="Age",
        data=rds_data,
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
    ))

For categorical variables, ``RDSmean`` returns one proportion per level.
``Race`` is stored as integer codes, so convert it to a category first;
otherwise it is treated as numeric and you get a single mean:

.. code-block:: python

    rds_data["Sex"] = rds_data["Sex"].astype("category")
    rds_data["Race"] = rds_data["Race"].astype("category")

    print(RDSmean(x="Race", data=rds_data, weight="WEIGHT"))

To estimate several variables at once, loop over the column names and stack
the tidy ``results`` tables:

.. code-block:: python

    rows = []
    for var in ["Race", "Sex"]:
        res = RDSmean(x=var, data=rds_data, weight="WEIGHT").results
        rows.append(res.assign(Variable=var))

    summary = pd.concat(rows, ignore_index=True)
    print(summary[["Variable", "Category", "Mean", "SE"]])

Tables
~~~~~~

A one-way table needs only ``x`` and ``data``:

.. code-block:: python

    print(RDStable(x="Sex", data=rds_data))

As with ``RDSmean``, a bootstrap method adds a summary of the resamples:

.. code-block:: python

    print(RDStable(x="Sex", data=rds_data, var_est="chain", boot_n=50))

For a two-way table, add ``y``. ``margins`` sets what the proportions are
taken over: row totals (1), column totals (2) or cell totals (3, the default).

.. code-block:: python

    print(RDStable(
        x="Sex",
        y="Race",
        data=rds_data,
        var_est="chain",
        boot_n=50,
        margins=1,  # row proportions
    ))

The proportions from a one-way table match those from ``RDSmean`` on the same
categorical variable, which is a useful check:

.. code-block:: python

    print(RDStable(x="Race", data=rds_data, weight="WEIGHT"))
    print(RDSmean(x="Race", data=rds_data, weight="WEIGHT"))

Counts in the table are always unweighted, even when a weight is supplied;
only the proportions are weighted.

Linear Regression
~~~~~~~~~~~~~~~~~

``RDSlm`` fits a linear model from a formula. The outcome must be numeric;
wrap categorical predictors in ``C()``.

.. code-block:: python

    model = RDSlm(
        formula="Outcome_cont ~ Age + C(Sex)",
        data=rds_data,
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
        residual_boot=True,
    )
    print(model)

A few things to know when reading the output:

* With weights, ``scale_weight=True`` (the default) rescales them to sum to the
  sample size.
* With weights and ``var_est="naive"``, standard errors are HC0 sandwich
  estimates.
* With a bootstrap method, the coefficients come from the original fit, but
  R-squared, the F-statistic, the residual standard error and the residual
  degrees of freedom are averages over the resamples.
* ``residual_boot=True`` uses the residual bootstrap. This helps when a sparse
  category of a predictor is missing from some resamples.

Logistic Regression
~~~~~~~~~~~~~~~~~~~

``RDSglm`` fits a logistic model and needs a binary outcome. ``Outcome_cat`` is
already coded 0/1, so 1 is the modeled event. (A text outcome with two levels
is recoded so that the alphabetically first level is the baseline.)

.. code-block:: python

    logit = RDSglm(
        formula="Outcome_cat ~ Age + C(Sex)",
        data=rds_data,
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
        residual_boot=False,
    )
    print(logit)

With a bootstrap method, the deviances, AIC and residual degrees of freedom are
averages over the resamples.

When the outcome has many missing values, some resamples can fail to fit and
are dropped. The residual bootstrap usually avoids this. Compare the
``Dropped_n`` line in the two outputs:

.. code-block:: python

    rds_miss = rds_data.copy()
    rds_miss.loc[rds_miss.index[:100], "Outcome_cat"] = np.nan

    for resid in [False, True]:
        print(RDSglm(
            formula="Outcome_cat ~ Age + C(Sex)",
            data=rds_miss,
            weight="WEIGHT",
            var_est="chain",
            boot_n=50,
            residual_boot=resid,
        ))

Visualization
-------------

Recruitment Networks
~~~~~~~~~~~~~~~~~~~~

``RDSnetgraph`` draws recruitment chains for chosen seeds and waves. Color the
nodes by a categorical variable with ``variable``:

.. code-block:: python

    seeds = ["1", "7", "13"]  # a few seeds keep the picture readable

    G = RDSnetgraph(
        data=rds_data,
        seed_ids=seeds,
        waves=[0, 1, 2, 3],
        layout="Spring",
        variable="Sex",
        title="Recruitment Chain by Sex",
    )

.. image:: _static/netgraph_sex.png
   :alt: Recruitment chains for seeds 1, 7 and 13, colored by sex
   :width: 100%

To set the colors yourself, pass one color per category, in sorted order of
the categories:

.. code-block:: python

    print(sorted(rds_data["Race"].dropna().unique()))

    G = RDSnetgraph(
        data=rds_data,
        seed_ids=seeds,
        waves=[0, 1, 2, 3],
        variable="Race",
        colors=["#1b9e77", "#d95f02", "#7570b3"],
        title="Recruitment Chain by Race",
    )

.. image:: _static/netgraph_race.png
   :alt: Recruitment chains for seeds 1, 7 and 13, colored by race
   :width: 100%

See :doc:`visualization` for all layouts and styling options.

Mapping
~~~~~~~

When latitude and longitude are available, ``RDSmap`` plots respondents and
the recruitment links between them on an interactive map. Check coordinate
coverage first:

.. code-block:: python

    print_map_info(rds_data, lat_column="Latitude", lon_column="Longitude")

Map the same three seeds, first alone and then with their recruits through
wave 3. With many seeds and waves the lines overlap heavily, so start small:

.. code-block:: python

    m_seeds = RDSmap(
        data=rds_data,
        lat="Latitude",
        long="Longitude",
        seed_ids=seeds,
        wave=[0],
        output_file="map_seeds.html",
    )

    m_waves = RDSmap(
        data=rds_data,
        lat="Latitude",
        long="Longitude",
        seed_ids=seeds,
        wave=[0, 1, 2, 3],
        output_file="map_waves_0_3.html",
    )

Leave out ``wave`` to include every wave.

Each call saves an HTML file you can open in a browser. In a Jupyter notebook,
the returned map also displays inline. The map below is ``map_waves_0_3.html``
from the toy data; drag and zoom to explore it.

.. raw:: html

   <iframe src="_static/map_waves_0_3.html" width="100%" height="450"
           style="border:1px solid #ddd;" loading="lazy"
           title="RDSmap output for the toy data"></iframe>