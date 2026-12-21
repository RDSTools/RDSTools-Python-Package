Examples
========

This page walks through a complete analysis of respondent-driven sampling (RDS)
data with RDS Tools, using the toy dataset that ships with the package. The
sections follow the order of an RDS analysis: data processing, sampling
variance, estimation and visualization. The code blocks build on one another
and are meant to be run in order.

The bootstrap examples use small numbers of resamples (``boot_n``) so that they
run quickly. For real analyses, use at least the default of 300 resamples.
Because resampling (and hotdeck imputation) is random, the numbers you get may
differ slightly from the output shown here.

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

    np.random.seed(615)  # makes the random parts of the examples repeatable
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", 30)

    data = load_toy_data()
    data.shape

.. code-block:: text

    (251, 14)

The toy dataset has 251 respondents and 14 columns: the respondent ID
(``ID``), the coupon each respondent redeemed (``CouponR``, missing for seeds),
the three coupons issued to each respondent (``Coupon1`` to ``Coupon3``), the
self-reported network size (``Degree``), and the survey variables ``Date``,
``Age``, ``Sex``, ``Race``, ``Outcome_cont``, ``Outcome_cat``, ``Latitude`` and
``Longitude``.

Data Processing
---------------

The ``RDSdata`` function is used to process survey data collected with RDS and
prepare it for use with the package's estimation and plotting functions. This
function takes the unique ID, the redeemed coupon numbers and the issued coupon
numbers from the original data. After preprocessing, the function returns a
data frame with renamed columns (``ID``, ``R_CP``, ``T_CP1`` to ``T_CPn``) and
several new variables. These include ``WAVE`` (recruitment round number, with
seeds marked as 0), ``S_ID`` (corresponding seed identifier), ``R_ID``
(recruiter's ID), ``SEED`` (binary indicator for seed status), ``CP_ISSUED``
(number of coupons distributed), ``CP_USED`` (number of coupons used for
recruitment), ``DEGREE_IMP`` (degree values after imputation) and ``WEIGHT``
(the inverse of ``DEGREE_IMP``). The new columns provide the information needed
by the estimation, resampling and plotting functions.

For practice purposes, users can use the toy data that is part of RDS Tools,
loaded with ``load_toy_data()``, and preprocess it with ``RDSdata`` as shown
below.

.. code-block:: python

    rds_data = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
    )

View the output data and the data types of each column. Note the new columns
after the preprocessing.

.. code-block:: python

    print(rds_data.head())
    print(rds_data.dtypes)

.. code-block:: text

      ID  R_CP T_CP1 T_CP2 T_CP3 DEGREE        Date  Age Sex  Race  Outcome_cont  Degree   Latitude   Longitude  \
    0  1  <NA>  4RVN  2XRJ  WK36   13.0  2022-05-19   34   F     2             2    13.0  34.314717  -86.467071
    1  2  4RVN  P0B0  2JZ5  B5EZ   33.0  2022-05-26   30   F     2            11    33.0  28.813202  -78.761023
    2  3  2XRJ  Z9ER  R4GA  DT8X    5.0  2022-05-30   37   F     3             3     5.0  31.868235  -75.215604
    3  4  WK36  F4C5  LS31  BNJV    5.0  2022-06-01   20   F     2             3     5.0  29.629926  -72.586583
    4  5  <NA>  YCVZ  2VVE  TRGX  500.0  2022-06-12   81   F     2             9   500.0  28.680557 -105.638899

       Outcome_cat R_ID  SEED WAVE S_ID  CP_ISSUED  CP_USED  DEGREE_IMP    WEIGHT
    0          0.0  NaN     1    0    1          3        3        13.0  0.076923
    1          0.0    1     0    1    1          3        0        33.0  0.030303
    2          0.0    1     0    1    1          3        0         5.0       0.2
    3          0.0    1     0    1    1          3        0         5.0       0.2
    4          0.0  NaN     1    0    5          3        0       500.0     0.002

    ID               string
    R_CP             string
    T_CP1            string
    T_CP2            string
    T_CP3            string
    DEGREE           string
    Date                str
    Age               int64
    Sex                 str
    Race              int64
    Outcome_cont      int64
    Degree          float64
    Latitude        float64
    Longitude       float64
    Outcome_cat     float64
    R_ID                str
    SEED              int64
    WAVE             object
    S_ID             string
    CP_ISSUED         int64
    CP_USED           int64
    DEGREE_IMP      Float64
    WEIGHT          Float64
    dtype: object

Respondents 1 and 5 are seeds: they have no redeemed coupon (``R_CP``) and no
recruiter (``R_ID``), their ``WAVE`` is 0 and ``SEED`` is 1. Respondents 2, 3
and 4 redeemed the three coupons issued to respondent 1, so their recruiter is
1, they belong to seed 1's chain (``S_ID``) and they are in wave 1.

A quick summary of the recruitment structure shows the number of seeds and how
many respondents were recruited in each wave:

.. code-block:: python

    print(rds_data["SEED"].sum())
    print(rds_data["WAVE"].value_counts().sort_index())

.. code-block:: text

    10
    WAVE
    0     10
    1     17
    2     13
    3     11
    4     22
    5     21
    6     22
    7     37
    8     30
    9     29
    10    20
    11    15
    12     3
    13     1
    Name: count, dtype: int64

The data contain 10 seeds, and recruitment continued for 13 waves.

Make sure that the ``unique_id`` column does not have missing values. In case
of missing data in the ``unique_id`` column, the function stops the
preprocessing with an error.

.. code-block:: python

    # Artificially create an NA in the 'ID' column
    df = data.copy()
    df.loc[0, "ID"] = np.nan

    df_new = RDSdata(
        data=df,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
    )

.. code-block:: text

    ValueError: Function operation has been interrupted. Please make sure there are no missing values in 'ID' before trying again.

If the degree variable contains missing values, the function imputes them
using either ``hotdeck``, ``mean`` or ``median`` imputation. Users can also
specify how zero values in the degree variable are imputed. By default, the
function uses ``hotdeck`` imputation in both cases; however, users can
explicitly control the imputation methods using the following code.

.. code-block:: python

    df_new = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
        zero_degree="mean",  # change the imputation method here
        NA_degree="mean",    # and here (if necessary)
    )

Compare the imputed degree variable (``DEGREE_IMP``) against the original
(``Degree``).

.. code-block:: python

    df_new["DEGREE_IMP"].describe()

.. code-block:: text

    count        251.0
    mean     21.182609
    std      36.022789
    min            1.0
    25%            2.0
    50%           14.0
    75%           33.0
    max          500.0
    Name: DEGREE_IMP, dtype: Float64

.. code-block:: python

    df_new["Degree"].describe()

.. code-block:: text

    count    237.000000
    mean      20.556962
    std       37.249643
    min        0.000000
    25%        2.000000
    50%        7.000000
    75%       35.000000
    max      500.000000
    Name: Degree, dtype: float64

The original variable has 14 missing values and a minimum of 0. After
imputation, all 251 respondents have a degree and the minimum is 1. Because
mean imputation gives every imputed respondent the same value (about 21), the
median of the imputed variable rises from 7 to 14.

The data from RDS studies have a unique feature of interconnections between
seeds and recruits. To better understand how seeds and recruits are related,
the code below draws the recruitment tree with ID ``"13"`` as the seed.

.. code-block:: python

    RDSnetgraph(
        data=rds_data,
        seed_ids=["13"],
        waves=[0, 1, 2],
        layout="Tree",
        title="Recruitment chain of seed 13",
        vertex_size=700,
        vertex_size_seed=1000,
        label_size=12,
        figsize=(6, 4),
    )

.. image:: _static/netgraph_seed13_tree.png
   :alt: Recruitment tree for seed 13
   :width: 100%

The default node sizes are chosen for large networks, so for a small chain like
this one the nodes are enlarged with ``vertex_size`` and ``vertex_size_seed``,
and ``figsize`` is reduced so the tree fills the figure. Check each row of the
output data against the picture.

.. code-block:: python

    df_network = rds_data[rds_data["S_ID"] == "13"].sort_values("WAVE")
    print(df_network[["ID", "R_ID", "S_ID", "WAVE", "SEED", "CP_ISSUED", "CP_USED"]])

.. code-block:: text

    ID R_ID S_ID WAVE  SEED  CP_ISSUED  CP_USED
    13  NaN   13    0     1          3        3
    17   13   13    1     0          3        0
    18   13   13    1     0          3        1
    19   13   13    1     0          3        2
    20   18   13    2     0          3        0
    21   19   13    2     0          3        0
    22   19   13    2     0          3        0

Seed 13 used all three of its coupons to recruit respondents 17, 18 and 19 in
wave 1. Respondent 18 then recruited respondent 20, and respondent 19 recruited
respondents 21 and 22, in wave 2.

Sampling Variance
-----------------

Although resampling is incorporated into the estimation functions, users who
wish to perform bootstrap resampling separately can use the ``RDSboot``
function. After preprocessing, make sure the data include the four required
variables: ``seed_id``, the ``seed`` indicator (numeric, binary),
``respondent_id`` and ``recruiter_id``. ``RDSdata`` creates all four (``S_ID``,
``SEED``, ``ID`` and ``R_ID``). Note that resampling of seeds and recruits is
conducted with replacement, so the resulting data frame will contain duplicate
respondent IDs.

.. code-block:: python

    RDSboot(data, respondent_id, seed_id, seed, recruiter_id, type, boot_n)

When using the ``RDSboot`` function, users can select one of three bootstrap
methods: (1) ``"tree_uni"``, (2) ``"tree_bi"``, (3) ``"chain"``. The ``boot_n``
argument controls the number of bootstrap resamples to be drawn. When used on
its own, the function returns only the resampled IDs (``ID``) along with the
sequential number of each bootstrap resample (``BOOT_N``).

In the ``tree_uni`` method, :math:`s` seeds are selected using Simple Random
Sampling with Replacement (SRSWR) from all seeds. For each selected seed, this
method (A) checks its recruit counts, (B) selects SRSWR of the recruit counts
from all recruits identified in Step A, and (C) repeats Steps A and B for each
sampled recruit in Step B. (D) Steps A, B and C continue until reaching the
last wave of each chain.

.. code-block:: python

    res_uni = RDSboot(data=rds_data, respondent_id="ID", seed_id="S_ID",
                      seed="SEED", recruiter_id="R_ID",
                      type="tree_uni", boot_n=1)
    res_uni = res_uni.merge(rds_data, on="ID")
    res_uni["SEED"].value_counts()

.. code-block:: text

    SEED
    0    17
    1    10
    Name: count, dtype: int64

For ``tree_uni``, since the seeds are selected with replacement, the resulting
number of seeds equals the number of seeds in the original data, but the
number of recruits varies. To check the resulting number of seeds, set
``boot_n=1``, run the function and merge the results with ``rds_data``. The
output should contain 10 seeds.

``tree_bi`` selects :math:`s` nodes using SRSWR from anywhere in all
recruitment chains as seeds. For each selected node, it (A) checks its
connected nodes (i.e., both recruiters and recruits) and their count, (B)
selects SRSWR of the same node count from all connected nodes identified in
Step A, and (C) repeats Steps A and B for each selected node in Step B, but
does not resample already resampled nodes. (D) Steps A, B and C are repeated
until reaching the end point of each chain (i.e., either the seed or the
recruits of the last wave).

.. code-block:: python

    res_bi = RDSboot(data=rds_data, respondent_id="ID", seed_id="S_ID",
                     seed="SEED", recruiter_id="R_ID",
                     type="tree_bi", boot_n=1)
    res_bi = res_bi.merge(rds_data, on="ID")
    res_bi["SEED"].value_counts()

.. code-block:: text

    SEED
    0    134
    1      2
    Name: count, dtype: int64

Because ``tree_bi`` starts from :math:`s = 10` nodes chosen anywhere in the
chains, most starting points are not original seeds, so the ``SEED`` column
counts only the original seeds that happened to be reached (here, two). The
number of starting points, not the number of original seeds, is what is kept
equal to :math:`s`.

``chain`` selects :math:`s` seeds using SRSWR from all seeds in the original
sample, and then retains all nodes in the chains created by each of the
resampled seeds.

.. code-block:: python

    res_chain = RDSboot(data=rds_data, respondent_id="ID", seed_id="S_ID",
                        seed="SEED", recruiter_id="R_ID",
                        type="chain", boot_n=1)
    res_chain = res_chain.merge(rds_data, on="ID")
    res_chain["SEED"].value_counts()

.. code-block:: text

    SEED
    0    238
    1     10
    Name: count, dtype: int64

The resulting data should have 10 seeds and a varying number of recruits. Here
the resample has 248 respondents. Run it again and the total changes, because
long chains may be drawn several times or not at all.

For many resamples on large data, ``RDSBootOptimizedParallel`` takes the same
arguments plus ``n_cores`` and spreads the work across CPU cores. See
:doc:`sampling_variance` for details.

Estimation
----------

RDS Tools has 4 estimation functions: (1) ``RDSmean``, (2) ``RDStable``, (3)
``RDSlm``, (4) ``RDSglm``. Users can control the use of weights, the selection
of variance estimation (see the Sampling Variance section above), as well as
the number of bootstrap resamples if one of the bootstrap variance estimation
approaches is used. Note that, before using the estimation functions, users
need to preprocess the data with ``RDSdata``.

.. code-block:: python

    rds_data = RDSdata(
        data=data,
        unique_id="ID",
        redeemed_coupon="CouponR",
        issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
        degree="Degree",
        NA_degree="hotdeck",
    )

Means
~~~~~

The output of ``RDSmean`` contains point estimates (either means for
continuous outcome variables or proportions for categorical outcome variables)
along with standard errors and additional information about the analysis. In
the examples below, ``RDSmean`` is used with a continuous variable. The basic
usage covers unweighted and weighted cases using naive variance estimation, as
shown in the example below.

.. code-block:: python

    print(RDSmean(x="Age", data=rds_data, var_est="naive"))

.. code-block:: text

    Mean                    39.434
    SE                      0.777

    Data_n                  251
    Analysis_n              251
    Weight                  Not weighted
    SE Method               naive

In this example, the first argument specifies the outcome variable, followed
by the ``data`` argument and the ``var_est`` method. The output shows the point
estimate and the associated standard error, calculated using the delta method.
Additional information about the analysis contains the number of observations
in the data (``Data_n``), the number of observations used for the analysis
(``Analysis_n``), whether the analysis is weighted or unweighted (``Weight``)
and the variance estimation method (``SE Method``). By default
(``na_rm=True``), observations with missing values in the outcome variable are
removed before estimation; with ``na_rm=False`` they are kept and the estimate
is ``NaN`` if any are present.

For a weighted analysis, users need to specify the weights in the ``weight``
argument. The example code below uses ``WEIGHT``, the inverse of the imputed
degree variable created by ``RDSdata``.

.. code-block:: python

    print(RDSmean(x="Age", data=rds_data, weight="WEIGHT"))

.. code-block:: text

    Mean                    33.313
    SE                      0.877

    Data_n                  251
    Analysis_n              251
    Weight                  Weighted
    SE Method               Naive

The weighted mean (33.3) is lower than the unweighted mean (39.4), which
suggests that older respondents in the toy data tend to report larger
networks and are therefore given less weight.

When using the bootstrap approaches for ``var_est``, please specify the number
of bootstrap resamples with the ``boot_n`` argument. By default, 300 bootstrap
resamples are used when ``boot_n`` is not specified.

.. code-block:: python

    print(RDSmean(
        x="Age",
        data=rds_data,
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
    ))

.. code-block:: text

    Mean                    33.313
    SE                      1.225

    Data_n                  251
    Analysis_n              251
    Weight                  Weighted
    SE Method               chain

    — Resample Summary —
    Iteration_n     50
    Dropped_n       0
    Resample_n      Mean    SD
                    248.0   106.77
                    Min     1Q      Med     3Q      Max
                     23     198     253     341     501

The point estimate is the same as in the naive weighted analysis; only the
standard error changes. Here the bootstrap standard error (1.225) is larger
than the naive one (0.877), reflecting the similarity of respondents within the
same recruitment chain. The last part of the output provides information on
the number of bootstrap resamples requested (``Iteration_n``), the number of
resamples that could not be used (``Dropped_n``) and descriptive statistics for
the sample sizes obtained in each resample (``Resample_n``). With the ``chain``
method the resample size varies widely (here from 23 to 501), because whole
chains of very different lengths are drawn.

If the ``weight`` argument is not specified, the point estimates are
calculated using the arithmetic mean instead of the weighted estimator.

``RDSmean`` can also be used with categorical variables, in which case it
returns one proportion per category. Character columns such as ``Sex`` are
treated as categorical automatically. ``Race``, however, is stored as integer
codes and would be treated as numeric, so convert it to a pandas category
first.

.. code-block:: python

    rds_data["Sex"] = rds_data["Sex"].astype("category")
    rds_data["Race"] = rds_data["Race"].astype("category")

    print(RDSmean(x="Race", data=rds_data, weight="WEIGHT"))

.. code-block:: text

     Category  Mean    SE
            1 0.372 0.042
            2 0.353 0.041
            3 0.276 0.038

    Data_n                  251
    Analysis_n              251
    Weight                  Weighted
    SE Method               Naive

Furthermore, ``RDSmean`` can be used for batch estimation. To perform the
batch estimation, users need to select their variables of interest and then
use ``RDSmean`` to estimate means and standard errors across the selected
variables. Each result's ``results`` attribute holds a tidy table, so the
tables can be stacked into one.

.. code-block:: python

    varlist = ["Race", "Sex"]

    tabs = []
    for v in varlist:
        out = RDSmean(x=v, data=rds_data, weight="WEIGHT")  # change the function arguments here
        tabs.append(out.results.assign(Variable=v))

    out = pd.concat(tabs, ignore_index=True)
    print(out[["Variable", "Category", "Mean", "SE"]])

.. code-block:: text

      Variable Category   Mean     SE
    0     Race        1  0.372  0.042
    1     Race        2  0.353  0.041
    2     Race        3  0.276  0.038
    3      Sex        F  0.489  0.043
    4      Sex        M  0.511  0.043

Tables
~~~~~~

RDS Tools enables users to estimate one-way and two-way tables, using either
naive or bootstrap resampling approaches to calculate the standard errors of
proportions. For a one-way table, users should specify a categorical variable
using the ``x`` argument and provide the data. The ``data`` argument must be
given by name, since by default the second argument is reserved for the
variable ``y``. Other arguments are optional. The basic output includes the
unweighted counts, the estimated proportions (as percentages), their
associated standard errors, and additional information about the analysis.

.. code-block:: python

    print(RDStable(x="Sex", data=rds_data))

.. code-block:: text

    Call:
    Sex
    -----------------------------------------
                           n        % (SE)
    -----------------------------------------
                  F      127    50.6 (3.16)
                  M      124    49.4 (3.16)
    -----------------------------------------
              TOTAL      251    100.0

    Data_n                  251
    Analysis_n              251
    Weight                  Not weighted
    SE Method               naive

As in ``RDSmean``, bootstrap methods can be specified in the ``var_est``
argument. The expanded output includes descriptive statistics for the resample
sizes obtained in each iteration.

.. code-block:: python

    print(RDStable(x="Sex", data=rds_data, var_est="chain", boot_n=50))

.. code-block:: text

    Call:
    Sex
    -----------------------------------------
                           n        % (SE)
    -----------------------------------------
                  F      127    50.6 (1.73)
                  M      124    49.4 (1.73)
    -----------------------------------------
              TOTAL      251    100.0

    Data_n                  251
    Analysis_n              251
    Weight                  Not weighted
    SE Method               chain

    - Resample Summary -
    Iteration_n     50
    Dropped_n       0
    Resample_n      Mean    SD
                    265.8   121.64
                    Min     1Q      Med     3Q      Max
                     27     164     260     308     628

For two-way tables, users should specify an additional categorical variable
using the argument ``y``. Furthermore, proportions can be calculated based on
row totals (``margins=1``), column totals (``margins=2``) or cell totals
(``margins=3``, the default).

.. code-block:: python

    print(RDStable(x="Sex", y="Race", data=rds_data,
                   var_est="chain", boot_n=50, margins=1))  # row totals

.. code-block:: text

    Call:
    Sex+Race
    --------------------------------------------------------------------------------------------
                                   1                   2                   3               TOTAL
                     n      %   (SE)     n      %   (SE)     n      %   (SE)         n         %
    --------------------------------------------------------------------------------------------
               F    36   28.3 (2.43)    44   34.6 (3.57)    47   37.0 (2.36)       127     100.0
               M    54   43.5 (2.83)    39   31.5 (2.84)    31   25.0 (2.32)       124     100.0
    --------------------------------------------------------------------------------------------
           TOTAL    90    N/A           83    N/A           78    N/A              251     100.0

    Data_n                  251
    Analysis_n              251
    Weight                  Not weighted
    SE Method               chain

    - Resample Summary -
    Iteration_n     50
    Dropped_n       0
    Resample_n      Mean    SD
                    265.7   115.56
                    Min     1Q      Med     3Q      Max
                     59     170     258     336     542

In addition to the information similar to the one-way table, the output
contains the n totals based on the specified margins. With row proportions,
each row adds up to 100%, and the column percentages in the ``TOTAL`` row are
shown as ``N/A``.

When a weight is supplied, only the proportions and standard errors are
weighted; the counts (``n``) are always the unweighted numbers of respondents.

For batch estimation, ``RDStable`` can be used with the following code. The
one-way results are stored in the ``results`` attribute, with the columns
``Counts``, ``Proportions`` and ``SE``.

.. code-block:: python

    varlist = ["Race", "Sex"]

    tabs = []
    for v in varlist:
        res = RDStable(x=v, data=rds_data, weight="WEIGHT").results
        tabs.append(pd.DataFrame({
            "Variable": v,
            "Category": res.index,
            "Mean": res["Proportions"].round(3).values,
            "SE": res["SE"].round(3).values,
        }))

    out = pd.concat(tabs, ignore_index=True)
    print(out)  # the results should equal the output from RDSmean

.. code-block:: text

      Variable Category   Mean     SE
    0     Race        1  0.372  0.042
    1     Race        2  0.353  0.041
    2     Race        3  0.276  0.038
    3      Sex        F  0.489  0.043
    4      Sex        M  0.511  0.043

The proportions and standard errors are equal to those from the ``RDSmean``
batch estimation above.

Linear Regression
~~~~~~~~~~~~~~~~~

Users can specify linear regression models using the ``RDSlm`` function. The
required arguments are ``formula`` and ``data``. In the formula argument, the
dependent variable must be numeric; a categorical or binary dependent variable
raises an error that directs users to ``RDSglm``. Optional arguments include
``weight``, ``scale_weight``, ``var_est``, ``boot_n`` and ``residual_boot``.

When one or more categorical variables specified in the model have a high
proportion of missing values, some categories may not appear in a bootstrap
resample, because the RDS bootstrap methods use sampling with replacement. In
this case, users can specify ``residual_boot=True`` (the default), which fits
the regression models using the residual bootstrap approach (see Davison &
Hinkley, 1997); ``residual_boot=False`` uses the case bootstrap instead.

If users use weights, then ``RDSlm`` and ``RDSglm`` by default rescale the
weights such that the sum of the weights equals the sample size
(``scale_weight=True``). This is necessary for numerical stability, in
particular for weighted logistic regression. If weights are used in
combination with the naive variance estimation approach, the standard errors
of the regression coefficients are calculated using the sandwich estimator
(HC0). If ``var_est`` is set to one of the bootstrap resampling approaches,
then the standard errors of the regression coefficients are calculated from
the resampled point estimates.

Below is the use of ``RDSlm`` with the ``chain`` bootstrap method of variance
estimation along with the residual bootstrap.

.. code-block:: python

    out = RDSlm(
        data=rds_data,
        formula="Age ~ Sex",
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
        residual_boot=True,
        scale_weight=False,
    )
    print(out)

.. code-block:: text

    Call:
    Age ~ Sex
    --------------------------------------------------------
    Coefficients:
               Estimate  Std.Error  t_values  p_values
    Intercept   32.5018     0.7753   41.9198    0.0000
    Sex[T.M]     0.8719     4.0563    0.2150    0.8300


    Residual standard error: 5.0607 on 245.38 degrees of freedom
    Multiple R-squared:  0.0136, Adjusted R-squared:  0.0079
    F-statistic: 1.3368 with p-value: 0.2487
    --------------------------------------------------------

    Data_n                  251
    Analysis_n              251
    Weight                  Weighted
    SE Method               chain

    — Resample Summary —
    Bootstrap Type  Residual
    Iteration_n     50
    Dropped_n       0
    Resample_n      Mean    SD
                    247.4   107.38
                    Min     1Q      Med     3Q      Max
                     26     169     251     319     565

The function output closely resembles that of the standard ``lm`` function in
R. The coefficients are the estimates from the model fitted to the full
sample, and their standard errors are the standard deviations of the
coefficients across the bootstrap resamples. The residual standard error,
degrees of freedom, :math:`R^2` values and the F-statistic are reported as
averages across the bootstrap resamples, whereas the t-values, the coefficient
p-values and the F p-value are calculated from the information given in the
output. The additional output is similar to that generated by ``RDSmean`` and
``RDStable``, with one addition: ``Bootstrap Type`` shows whether the residual
or the case bootstrap was used.

In this example, men in the toy data are on average 0.87 years older than
women in the weighted analysis, but the bootstrap standard error (4.06) is
large and the difference is not significant (p = 0.83). Because the resamples
vary in size, the averaged residual degrees of freedom (245.38) is not a whole
number.

Logistic Regression
~~~~~~~~~~~~~~~~~~~

For ``RDSglm``, users need to specify a binary dependent variable: a
character or categorical variable with two levels, or a numeric variable coded
0/1. A two-level character variable is recoded so that the alphabetically
first level is the baseline (0) and the second is the modeled outcome (1); the
output states this direction explicitly. All other arguments remain the same
as those used in the linear model.

.. code-block:: python

    out = RDSglm(
        data=rds_data,
        formula="Sex ~ Age",
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
        residual_boot=False,
        scale_weight=True,
    )
    print(out)

.. code-block:: text

    Call:
    Sex ~ Age
    --------------------------------------------------------
    Coefficients:
               Estimate  Std.Error  z value  p_values
    Intercept   -0.2570     0.9290  -0.2767    0.7820
    Age          0.0082     0.0200   0.4087    0.6827

    Coefficients: log-odds of M vs. reference F
        Null deviance: 364.3  on 250.0000  degrees of freedom
    Residual deviance: 362.8  on 257.0200  degrees of freedom
    AIC: 366.8
    --------------------------------------------------------

    Data_n                  251
    Analysis_n              251
    Weight                  Weighted
    SE Method               chain

    — Resample Summary —
    Bootstrap Type  Case
    Iteration_n     50
    Dropped_n       0
    Resample_n      Mean    SD
                    259.0   109.91
                    Min     1Q      Med     3Q      Max
                     31     167     253     321     535

Here ``Sex`` is coded F = 0 and M = 1, so the coefficients are the log-odds of
being male. The null and residual deviances, their degrees of freedom and the
AIC are reported as averages across the bootstrap resamples. The z-values and
coefficient p-values are calculated using information from the output. Note
that the null deviance's degrees of freedom (250) come from the original fit,
while the residual degrees of freedom (257.02) is an average over resamples,
which can be larger than the original sample; the two are therefore not
directly comparable.

Resamples that cannot be fitted, for example because the outcome is perfectly
separated in that resample, are dropped and counted in ``Dropped_n``. This
becomes more likely when the outcome has many missing values. The example below
sets ``Sex`` to missing for the first 100 respondents and uses the residual
bootstrap.

.. code-block:: python

    rds_data_miss = rds_data.copy()
    rds_data_miss.loc[rds_data_miss.index[:100], "Sex"] = np.nan

    out = RDSglm(
        data=rds_data_miss,
        formula="Sex ~ Age",
        weight="WEIGHT",
        var_est="chain",
        boot_n=50,
        residual_boot=True,
        scale_weight=True,
    )
    print(out)

.. code-block:: text

    RuntimeWarning: 1 of 50 resamples were dropped and excluded from the standard errors (49 retained). The remaining 1 were skipped as degenerate (perfect fit / separation).

    Call:
    Sex ~ Age
    --------------------------------------------------------
    Coefficients:
               Estimate  Std.Error  z value  p_values
    Intercept   -0.0101     0.7985  -0.0126    0.9899
    Age          0.0045     0.0213   0.2136    0.8309

    Coefficients: log-odds of M vs. reference F
        Null deviance: 238.2  on 150.0000  degrees of freedom
    Residual deviance: 236.6  on 172.3061  degrees of freedom
    AIC: 240.6
    --------------------------------------------------------

    Data_n                  251
    Analysis_n              151
    Weight                  Weighted
    SE Method               chain

    — Resample Summary —
    Bootstrap Type  Residual
    Iteration_n     50
    Dropped_n       1
    Resample_n      Mean    SD
                    174.3   93.8
                    Min     1Q      Med     3Q      Max
                     23     102     167     240     407

``Analysis_n`` now shows that only 151 of the 251 respondents are used. One
resample was dropped as degenerate (``Dropped_n`` is 1), and a single warning
before the output summarizes how many resamples were dropped and why. The
standard errors are based on the remaining 49 resamples.

Visualization
-------------

The RDS Tools package supports visualization of respondents' networks and the
geographic distribution of recruitment waves. Users can generate network plots
to examine recruitment chains overall or by some characteristic, as well as
geographic maps that display participant locations and the geographic spread
of recruitment. These visualizations aid in understanding the structure of the
chains and the geographic reach of RDS studies.

With all 10 seeds and 13 waves, the plots become crowded, so the examples
below use three seeds (1, 7 and 13) and waves 0 to 3.

Recruitment Networks
~~~~~~~~~~~~~~~~~~~~

When the goal is to plot recruitment chains by group, the ``RDSnetgraph``
function needs the preprocessed data, the seeds and waves to include, and a
character or categorical variable. The specified variable determines the
coloring of the nodes, allowing visual differentiation among the groups in the
data. Seeds are drawn larger than recruits, and each arrow points from a
recruiter to a recruit. Users can customize the plot by specifying a title,
the layout, the colors, and arguments that control the size of nodes, edges
and labels.

.. code-block:: python

    seeds = ["1", "7", "13"]

    RDSnetgraph(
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

Colors are assigned to the categories in sorted order. To choose the colors,
pass one color per category with ``colors``.

.. code-block:: python

    print(sorted(rds_data["Race"].dropna().unique()))

    RDSnetgraph(
        data=rds_data,
        seed_ids=seeds,
        waves=[0, 1, 2, 3],
        variable="Race",
        colors=["#1b9e77", "#d95f02", "#7570b3"],
        title="Recruitment Chain by Race",
    )

.. code-block:: text

    [1, 2, 3]

.. image:: _static/netgraph_race.png
   :alt: Recruitment chains for seeds 1, 7 and 13, colored by race
   :width: 100%

The ``Spring`` layout places nodes partly at random, so the picture differs a
little each time it is drawn. See :doc:`visualization` for the other layouts
and styling options.

Mapping
~~~~~~~

When longitude and latitude are available, users can plot the distribution of
recruitment overall or for each wave. The ``RDSmap`` function allows explicit
control of the waves and seeds in the plot. If ``wave`` is not specified, all
available waves are included. Before mapping, ``print_map_info`` shows the
available seeds and waves and how many respondents have usable coordinates.

.. code-block:: python

    print_map_info(rds_data, lat_column="Latitude", lon_column="Longitude")

.. code-block:: text

    RDS Mapping Information
    ==================================================
    Available Seeds: ['1', '12', '13', '14', '23', '24', '5', '6', '7', '8']
    Available Waves: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

    Total participants: 251
    Participants with coordinates: 251 (100.0%)
    Participants missing coordinates: 0 (0.0%)

    Coordinate columns: Latitude, Longitude
    ==================================================

Note that the seed IDs are sorted as text, so ``'12'`` comes before ``'5'``.
The code below maps the three seeds and their recruits through wave 3.

.. code-block:: python

    m = RDSmap(
        data=rds_data,
        lat="Latitude",
        long="Longitude",
        seed_ids=seeds,
        wave=[0, 1, 2, 3],
        seed_color="navy",
        seed_radius=7,
        recruit_color="darkorange",
        recruit_radius=7,
        line_color="black",
        line_weight=2,
        output_file="map_waves_0_3.html",
    )

The map is saved as an HTML file and can be opened in any web browser (set
``open_browser=True`` to open it automatically). In a Jupyter notebook, the
returned map is also displayed directly below the cell. Seeds and recruits are
drawn in different colors, lines connect each recruiter to their recruits, and
clicking a marker shows the seed and respondent IDs.

.. raw:: html

   <iframe src="_static/map_waves_0_3.html" width="100%" height="450"
           style="border:1px solid #ddd;" loading="lazy"
           title="RDSmap output for the toy data"></iframe>

References
----------

Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap methods and their
application*. Cambridge University Press.

Salganik, M. J. (2006). Variance estimation, design effects, and sample size
calculations for respondent-driven sampling. *Journal of Urban Health*, 83(1),
i98-i112.

Volz, E., & Heckathorn, D. D. (2008). Probability based estimation theory for
respondent driven sampling. *Journal of Official Statistics*, 24(1), 79-97.