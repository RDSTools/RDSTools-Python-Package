Sampling Variance
=================

Variance estimation with bootstrap chain and tree methods. Although resampling is incorporated within the estimation functions, users who wish to perform resampling separately can use RDSboot or RDSBootOptimizedParallel. After preprocessing with RDSdata, ensure the presence of at least four variables: respondent ID, seed ID, seed indicator, and recruiter ID. Note that the sampling of respondents (seeds and recruits) is conducted with replacement, and the resulting data frame will contain duplicates.

There are three bootstrap methods available: 'chain', 'tree_uni', 'tree_bi'

The three resampling methods each keep the number of seeds in a given resample consistent with the number of seeds in the original sample (:math:`s`).

'chain' selects :math:`s` seeds using SRSWR from all seeds in the original sample, and then retains all nodes in the chains created by each of the resampled seeds.

In the 'tree_uni' method, :math:`s` seeds are selected using Simple Random Sampling with Replacement (SRSWR) from all seeds. For each selected seed, this method (A) checks its recruit counts, (B) selects SRSWR of the recruits counts from all recruits identified in Step A, and (C) repeats Steps A and B for each sampled recruit in Step B. (D) Steps A, B, and C continue until reaching the last wave of each chain.

'tree_bi' selects :math:`s` nodes using SRSWR from anywhere in all recruitment chains as seeds. For each selected node, it (A) checks its connected nodes (i.e., both recruiters and recruits) and their count, (B) selects SRSWR of the same node count from all connected nodes identified in Step A, and (C) repeats Steps A and B for each selected node in Step B, but does not resample already resampled nodes. (D) Steps A, B, and C are repeated until reaching the end point of each chain (i.e., either the seed or the recruits of the last wave).


RDSboot - Standard Bootstrap
----------------------------

Bootstrap Resampling for Respondent Driven Sampling (RDS). This function performs resampling RDS sample data by bootstrapping edges in recruitment trees or bootstrapping recruitment chains as a whole.


.. _rdsboot-usage:

Usage
~~~~~

.. code-block:: python

    RDSboot(data, respondent_id, seed_id, seed, recruiter_id, type, boot_n)

.. _rdsboot-arguments:

Arguments
~~~~~~~~~

**data**
    pd.DataFrame. The input DataFrame containing RDS data.

**respondent_id**
    str. Name of the column containing respondent IDs - A variable indicating respondent ID.

**seed_id**
    str. Name of the column containing seed IDs - A variable indicating seed ID.

**seed**
    str. Name of the column containing seed indicators - A variable indicating whether a particular respondent is seed or not.

**recruiter_id**
    str. Name of the column containing recruiter IDs - A variable indicating recruiter ID.

**type**
    str. One of the bootstrap methods: 'chain', 'tree_uni', 'tree_bi'.

**boot_n**
    int. Specifies the number of resamples.

.. _rdsboot-returns:

Returns
~~~~~~~

**pd.DataFrame**
    Returns a data frame consisting of the following elements:

    * **ID**: A variable indicating respondent ID
    * **BOOT_N**: An indicator variable for each resample iteration

.. _rdsboot-example:

Example
~~~~~~~

.. code-block:: python

    from RDSTools import RDSboot

    # Bootstrap resampling
    boot_results = RDSboot(
        data=rds_data,
        respondent_id='ID',
        seed_id='S_ID',
        seed='SEED',
        recruiter_id='R_ID',
        type='tree_uni',
        boot_n=1000
    )

RDSBootOptimizedParallel - Parallel Bootstrap
---------------------------------------------

Parallelized Bootstrap Resampling for Respondent Driven Sampling (RDS). This function performs resampling RDS sample data by bootstrapping edges in recruitment trees or bootstrapping recruitment chains as a whole with parallel processing.

Combines:
1. Dictionary-based lookups for 1.2-1.6x speedup
2. Multi-core parallelization

.. _rdsbootoptimizedparallel-usage:

Usage
~~~~~

.. code-block:: python

    RDSBootOptimizedParallel(data, respondent_id, seed_id, seed, recruiter_id, type, boot_n, n_cores=2)

.. _rdsbootoptimizedparallel-arguments:

Arguments
~~~~~~~~~

**data**
    pd.DataFrame. The input DataFrame containing RDS data.

**respondent_id**
    str. Name of the column containing respondent IDs - A variable indicating respondent ID.

**seed_id**
    str. Name of the column containing seed IDs - A variable indicating seed ID.

**seed**
    str. Name of the column containing seed indicators - A variable indicating whether a particular respondent is seed or not.

**recruiter_id**
    str. Name of the column containing recruiter IDs - A variable indicating recruiter ID.

**type**
    str. One of the bootstrap methods: 'chain', 'tree_uni', 'tree_bi'.

**boot_n**
    int. Specifies the number of resamples.

**n_cores**
    int, optional. Number of cores to use for parallel processing. If None, uses all available cores. Default is 2.

.. _rdsbootoptimizedparallel-returns:

Returns
~~~~~~~

**pd.DataFrame**
    Returns a data frame consisting of the following elements:

    * **ID**: A variable indicating respondent ID
    * **BOOT_N**: An indicator variable for each resample iteration

.. _rdsbootoptimizedparallel-example:

Example
~~~~~~~

.. code-block:: python

    from RDSTools import RDSBootOptimizedParallel

    # Parallel bootstrap resampling with 4 cores
    boot_results = RDSBootOptimizedParallel(
        data=rds_data,
        respondent_id='ID',
        seed_id='S_ID',
        seed='SEED',
        recruiter_id='R_ID',
        type='tree_uni',
        boot_n=1000,
        n_cores=4
    )


Working with Results
--------------------

The bootstrap results can be merged with the original data to examine resampled characteristics:

.. code-block:: python

    # Get first bootstrap sample
    sample_1 = boot_results[boot_results['BOOT_N'] == 1]

    # Merge with original data
    merged = pd.merge(sample_1, rds_data, on='ID')

    # Check characteristics
    print(f"Original sample size: {len(rds_data)}")
    print(f"Bootstrap sample size: {len(merged)}")
    print(f"Original seeds: {rds_data['SEED'].sum()}")
    print(f"Bootstrap seeds: {merged['SEED'].sum()}")

Performance Considerations
--------------------------

For large datasets or high numbers of resamples, consider using the parallel version:

.. code-block:: python

    # For large-scale bootstrap operations
    boot_results = RDSBootOptimizedParallel(
        data=rds_data,
        respondent_id='ID',
        seed_id='S_ID',
        seed='SEED',
        recruiter_id='R_ID',
        type='tree_uni',
        boot_n=10000,  # Large number of resamples
        n_cores=8  # Use 8 cores for parallel processing
    )
