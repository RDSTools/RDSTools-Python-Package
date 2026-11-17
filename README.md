# RDS Tools

A Python package for Respondent-Driven Sampling (RDS) analysis and bootstrap resampling with parallel processing capabilities.

## Table of Contents

1. [Installation](#installation)
2. [Example Dataset](#example-dataset)
3. [Data Processing](#data-processing)
4. [Estimation](#estimation)
   - [Means](#means)
   - [Tables](#tables)
   - [Regression](#regression)
5. [Sampling Variance](#sampling-variance)
6. [Visualization](#visualization)
   - [Recruitment Networks](#recruitment-networks)
   - [Geographic Mapping](#geographic-mapping)
7. [Performance Enhancement](#performance-enhancement)
8. [Requirements](#requirements)

## Installation
```bash
pip install RDSTools
```

For development (from source):
```bash
git clone https://github.com/RDSTools/RDSTools-Python-Package.git
cd RDSTools-Python-Package/RDSTools
pip install -e .
```

## Example Dataset

RDSTools includes a toy dataset for testing and learning. You can load it in three ways:

### Method 1: Using load_toy_data() (Recommended)

```python
from RDSTools import load_toy_data, RDSdata

# Load the example dataset
toy_data = load_toy_data()
print(f"Loaded {len(toy_data)} observations")

# Process it with RDSdata
rds_data = RDSdata(
    data=toy_data,
    unique_id="ID",
    redeemed_coupon="CouponR",
    issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
    degree="Degree"
)
```

### Method 2: Using the RDSToolsToyData variable

```python
from RDSTools import RDSToolsToyData, RDSdata

# The dataset is automatically loaded
rds_data = RDSdata(
    data=RDSToolsToyData,
    unique_id="ID",
    redeemed_coupon="CouponR",
    issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
    degree="Degree"
)
```

### Method 3: Getting the file path

```python
from RDSTools import get_toy_data_path
import pandas as pd

# Get the path and load manually
path = get_toy_data_path()
toy_data = pd.read_csv(path)
```

## Data Processing

The `RDSdata()` function processes respondent-driven sampling data by reconstructing recruitment chains, calculating wave numbers, identifying seeds, and imputing missing degree values. It tracks how participants recruited one another through coupon redemption. **Use RDSdata before applying any estimation or plotting functions from the RDSTools package.**

### Usage

```python
RDSdata(data, unique_id, redeemed_coupon, issued_coupons, degree, zero_degree="hotdeck", NA_degree="hotdeck")
```

### Arguments

- **data**: pandas.DataFrame. Should contain an ID variable for sample case, corresponding redeemed coupon code, and issued coupon code.

- **unique_id**: str. The column name of the column with respondent IDs.

- **redeemed_coupon**: str. The column name of the column with coupon codes redeemed by respondents when participating in the study.

- **issued_coupons**: list of str. The column name of the column with coupon codes issued to respondents (i.e., coupons given to respondents to recruit their peers). If multiple coupons are issued, list all coupon code variables.

- **degree**: str. The column name of the column with degree (i.e., network size) reported by respondents.

- **zero_degree**: str, optional. Used to set the method for handling zero values in the 'degree' variable. Three available methods are: mean imputation, median imputation, and hotdeck imputation. Default: 'hotdeck'.

- **NA_degree**: str, optional. Used to set the method for handling missing values in the 'degree' variable. Three available methods are: mean imputation, median imputation, and hotdeck imputation. Default: 'hotdeck'.

### Example

```python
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

print(f"Seeds: {rds_data['SEED'].sum()}")
print(f"Max wave: {rds_data['WAVE'].max()}")
```

## Estimation

### Means

Estimating mean with respondent driven sampling sample data. This function calculates weighted or unweighted means for either a continuous or a categorical variable (one proportion per level for categorical variables). Standard errors are calculated using naive or resampling approaches from 'RDSboot'.

```python
from RDSTools import RDSmean

# Basic mean calculation
result = RDSmean(
    x='Age',
    data=rds_data,
    weight='WEIGHT',
    var_est='chain',
    boot_n=1000
)

# With optional returns
result, bootstrap_means = RDSmean(
    x='Age',
    data=rds_data,
    var_est='chain',
    boot_n=1000,
    return_bootstrap_means=True
)

# With both optional returns
result, bootstrap_means, node_counts = RDSmean(
    x='Age',
    data=rds_data,
    var_est='chain', 
    boot_n=1000,
    return_bootstrap_means=True,
    return_node_counts=True
)
```

### Tables

Estimating one and two-way tables with respondent driven sampling sample data. One-way tables are constructed by specifying a categorical variable for x argument only. Two-way tables are constructed by specifying two categorical variables for x and y arguments. Standard errors of proportions are calculated using naive or resampling approaches from 'RDSboot'.

```python
from RDSTools import RDStable

# One-way table
result = RDStable(
    x="Sex",
    data=rds_data,
    var_est='chain',
    boot_n=1000
)

# Two-way table
result = RDStable(
    x="Sex",
    y="Race", 
    data=rds_data,
    var_est='chain',
    boot_n=1000,
    margins=1  # row proportions
)

# With optional returns
result, bootstrap_tables = RDStable(
    x="Sex",
    y="Race",
    data=rds_data,
    var_est='chain',
    boot_n=1000,
    return_bootstrap_tables=True
)
```

### Regression

Regression modeling with Respondent-Driven Sampling (RDS) sample data is split into two functions, mirroring R's `lm` / `glm`:

- **`RDSlm()`** — linear regression for a **numeric (continuous)** outcome (mimics R's `lm`).
- **`RDSglm()`** — logistic regression for a **binary** outcome (mimics R's `glm` with `family = binomial`).

Each function fits only its own model type: passing a binary/categorical outcome to `RDSlm` (or a numeric/continuous outcome to `RDSglm`) raises a `ValueError` pointing you to the other function. Standard errors of regression coefficients are calculated using naive or resampling approaches from 'RDSboot'. `var_est` must be `None`, `'naive'`, `'chain'`, `'tree_uni'` or `'tree_bi'`; any other value raises a `ValueError`. For weighted naive fits, standard errors are HC0 (heteroskedasticity-consistent) robust standard errors (labelled `Naive (HC0)` in the output when `scale_weight=True`, the default); unweighted naive fits use model-based standard errors, and bootstrap standard errors are the standard deviation of the resampled estimates. The formula syntax follows R-style/patsy conventions.

#### Linear regression — `RDSlm`

```python
from RDSTools import RDSlm

# Linear regression (continuous dependent variable)
result = RDSlm(
    formula="Outcome_cont ~ Age + Sex",
    data=rds_data,
    weight='WEIGHT',
    var_est='chain',
    boot_n=1000
)

# Use C() to explicitly mark categorical predictors
# This matters for numeric codes: Race is stored as 1/2/3 and would
# otherwise be treated as a continuous predictor
result = RDSlm(
    formula="Outcome_cont ~ Age + Sex + C(Race)",
    data=rds_data,
    var_est='chain',
    boot_n=1000
)

# With optional returns
result, bootstrap_estimates = RDSlm(
    formula="Outcome_cont ~ Age + Sex",
    data=rds_data,
    var_est='chain',
    boot_n=1000,
    return_bootstrap_estimates=True
)
```

#### Logistic regression — `RDSglm`

```python
from RDSTools import RDSglm

# Logistic regression (binary dependent variable)
result = RDSglm(
    formula="Sex ~ Age + C(Race)",
    data=rds_data,
    var_est='chain',
    boot_n=1000
)

# Outcome_cat is already coded 0/1 and is left as supplied
result = RDSglm(
    formula="Outcome_cat ~ Age + Sex",
    data=rds_data,
    weight='WEIGHT',
    var_est='chain',
    boot_n=1000
)
```

A two-level outcome is coded so that the alphabetically-first level is the baseline (0) and the second is the modeled success (1); the output states the direction explicitly, e.g. `Coefficients: log-odds of M vs. reference F`. An outcome already supplied as numeric 0/1 is left as coded (success = 1, baseline = 0).

**Note on Categorical Variables:** Use `C()` around predictor names to treat them as categorical. This is important when:
- Variables are numeric codes (e.g., `Race` coded as 1/2/3)
- You want to ensure proper dummy variable creation
- Variables might be interpreted as continuous otherwise

**Residual vs. case bootstrap (`residual_boot`):** with a resampling `var_est`, `RDSlm` and `RDSglm` use the residual bootstrap by default (`residual_boot=True`, as in R). Set `residual_boot=False` to use the case (network) bootstrap instead. `residual_boot` is ignored for naive standard errors. Both options report the same coefficients and differ only in the standard errors. The residual bootstrap is useful when categorical predictors have enough missingness that levels drop out of resamples. In `RDSglm` it regenerates the outcome from the fitted model, which assumes the model is correct and typically yields smaller SEs, so state which one you used. See the [full documentation](https://rdstools-python-package.readthedocs.io/en/latest/) for details.

```python
# Case (network) bootstrap instead of the default residual bootstrap
result = RDSglm(
    formula="Sex ~ Age + C(Race)",
    data=rds_data,
    var_est='chain',
    boot_n=1000,
    residual_boot=False
)
```

## Sampling Variance

Bootstrap Resampling for Respondent Driven Sampling (RDS). Although resampling is incorporated within the estimation functions, users who wish to perform resampling separately can use `RDSboot()` or `RDSBootOptimizedParallel()`. After preprocessing with RDSdata, ensure the presence of at least four variables: `ID`, `S_ID`, `SEED`, and `R_ID`. Note that the sampling of respondents (seeds and recruits) is conducted with replacement, and the resulting data frame will contain duplicates.

```python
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

# Parallel bootstrap for better performance
from RDSTools import RDSBootOptimizedParallel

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
```

### Bootstrap Methods

Three resampling methods are available. Each sets the number of seeds in a given resample to be consistent with the number of seeds in the original sample (s).

#### Bootstrap Chain

- **chain**: Selects (s) seeds using SRSWR from all seeds in the original sample, and then retains all nodes in the chains created by each of the resampled seeds.

#### Resample Tree Unidirectional

- **tree_uni**: (s) seeds are selected using Simple Random Sampling with Replacement (SRSWR) from all seeds. For each selected seed, this method (A) checks its recruit counts, (B) selects SRSWR of the recruits counts from all recruits identified in Step A, and (C) repeats Steps A and B for each sampled recruit in Step B. (D) Steps A, B, and C continue until reaching the last wave of each chain.

#### Bootstrap Tree Bidirectional

- **tree_bi**: Selects (s) nodes using SRSWR from anywhere in all recruitment chains as seeds. For each selected node, it (A) checks its connected nodes (i.e., both recruiters and recruits) and their count, (B) selects SRSWR of the same node count from all connected nodes identified in Step A, and (C) repeats Steps A and B for each selected node in Step B, but does not resample already resampled nodes. (D) Steps A, B, and C are repeated until reaching the end point of each chain (i.e., either the seed or the recruits of the last wave).

## Visualization

### Recruitment Networks

Visualize recruitment relationships through network graphs with various layout options and customizable styling.

```python
from RDSTools import RDSnetgraph, get_available_seeds, get_available_waves

# Get available seeds and waves
seeds = get_available_seeds(rds_data)
waves = get_available_waves(rds_data)

# Basic network graph
G = RDSnetgraph(
    data=rds_data,
    seed_ids=seeds[:2],
    waves=waves[:4],
    layout='Spring'
)

# Color nodes by demographic variable
G = RDSnetgraph(
    data=rds_data,
    seed_ids=seeds[:2],
    waves=waves[:3],
    layout='Spring',
    variable='Sex',
    title='Recruitment Network by Sex',
    save_path='network.png'
)

# Different layout options
G = RDSnetgraph(
    data=rds_data,
    seed_ids=['1'],
    waves=[0, 1, 2, 3, 4],
    layout='Tree',  # Options: 'Spring', 'Tree', 'Circular', 'Kamada-Kawai'
    figsize=(12, 10)
)
```

**Key Parameters:**
- `seed_ids` - List of seed IDs to include in the graph
- `waves` - List of wave numbers to include in the graph
- `variable` - Column name to color nodes by (optional; defaults to seed/non-seed coloring)
- `colors` - List of colors for the categories of `variable`, in sorted category order. Must match the number of categories exactly
- `title` - Plot title (default: generated from the selected waves, e.g. "Recruitment Chain — Waves 0–3", with "(grouped by …)" added when `variable` is set)
- `vertex_size_seed` - Size of seed nodes (default: 100)
- `vertex_size` - Size of non-seed nodes (default: 90)
- `seed_color` - Color of seed nodes when `variable` is not used (default: "#377EB8", blue)
- `nonseed_color` - Color of non-seed nodes when `variable` is not used (default: "#E41A1C", red)
- `edge_width` - Thickness of recruitment edges (default: 1.5)
- `label_size` - Font size of node ID labels in points (default: 14); reduce on dense chains
- `layout` - Graph layout: 'Spring' (default), 'Circular', 'Kamada-Kawai', 'Grid', 'Star', 'Random', or 'Tree'
- `figsize` - Matplotlib figure size as (width, height) (default: (14, 12))
- `show_plot` - Whether to display the plot (default: True)
- `save_path` - Path to save the figure (default: None, not saved)

Labels stay legible whatever colors you pick: the `Tree` layout draws them inside the node in white or black, whichever contrasts; other layouts place them just outside it. Note that `vertex_size` is on the NetworkX scale and is scaled down automatically for the non-`Tree` layouts, which use igraph.


### Geographic Mapping

When longitude and latitude data are available, users can create interactive maps showing participant distributions and recruitment patterns across geographic areas.

```python
from RDSTools import RDSmap, get_available_seeds, get_available_waves, print_map_info

# Check available data for mapping
print_map_info(rds_data, lat_column='Latitude', lon_column='Longitude')

# Get available seeds and waves
seeds = get_available_seeds(rds_data)
waves = get_available_waves(rds_data)
print(f"Available seeds: {seeds}")
print(f"Available waves: {waves}")

# Simplest map - uses all available waves by default
m = RDSmap(
    data=rds_data,
    lat='Latitude',
    long='Longitude',
    seed_ids=['1', '2'],
    output_file='my_rds_map.html'
)

# Basic map with specific waves
m = RDSmap(
    data=rds_data,
    lat='Latitude',
    long='Longitude',
    seed_ids=['1', '2'],
    wave=[0, 1, 2, 3],
    output_file='my_rds_map.html'
)

# Map with custom styling
m = RDSmap(
    data=rds_data,
    lat='Latitude',
    long='Longitude',
    seed_ids=['1', '2', '3'],
    wave=[0, 1, 2, 3, 4],
    seed_color='red',
    seed_radius=7,
    recruit_color='blue',
    recruit_radius=7,
    line_color='black',
    line_weight=2,
    zoom_start=5,
    output_file='geographic_map.html',
    open_browser=True
)

# Using helper functions for seed and wave selection
m = RDSmap(
    data=rds_data,
    lat='Latitude',
    long='Longitude',
    seed_ids=seeds[:3],
    wave=waves[:4],
    line_type='5,6',  # Dashed lines
    output_file='custom_map.html'
)
```

**Key Parameters:**
- `lat` - Column name for latitude coordinates
- `long` - Column name for longitude coordinates
- `seed_ids` - List of seed IDs to display
- `wave` - List of wave numbers to display (optional, defaults to all available waves)
- `seed_color` - Color of seed markers (default: "navy")
- `seed_radius` - Size of seed markers (default: 7)
- `recruit_color` - Color of recruit markers (default: "dark orange")
- `recruit_radius` - Size of recruit markers (default: 7)
- `line_color` - Color of recruitment lines (default: "black")
- `line_weight` - Thickness of recruitment lines (default: 2)
- `line_type` - Optional dash pattern for lines (e.g., '5,6')
- `zoom_start` - Initial map zoom level (default: 5)
- `output_file` - Name of HTML file to save (default: 'participant_map.html')
- `open_browser` - Whether to open map in browser automatically (default: False)

## Performance Enhancement

The package includes parallel processing for bootstrap methods. Unidirectional and bidirectional bootstrap sampling methods benefit the most from parallel processing.

```python
# Use parallel processing for faster bootstrap
result = RDSmean(
    x='Age',
    data=rds_data,
    var_est='tree_uni',
    boot_n=2000,
    n_cores=8  # Use 8 cores for parallel processing
)
```

### Performance Comparison

With 252 observations:

| Cores | Bootstrap Samples | Standard Time | Parallel Time | Speedup |
|-------|-------------------|---------------|---------------|---------|
| 1     | 1000             | 120s          | 120s          | 1.0x    |
| 4     | 1000             | 120s          | 18s           | 6.7x    |
| 8     | 1000             | 120s          | 12s           | 10.0x   |

## Complete Example Workflow

```python
from RDSTools import (
    load_toy_data, RDSdata, RDSboot, RDSmean, RDStable, RDSlm, RDSglm,
    RDSmap, RDSnetgraph, get_available_seeds, get_available_waves, print_map_info
)

# 1. Load and process data
# Option A: Use the included toy dataset
toy_data = load_toy_data()
rds_data = RDSdata(
    data=toy_data,
    unique_id="ID",
    redeemed_coupon="CouponR",
    issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
    degree="Degree"
)

# Option B: Load your own data
# import pandas as pd
# data = pd.read_csv("survey_data.csv")
# rds_data = RDSdata(
#     data=data,
#     unique_id="ID",
#     redeemed_coupon="CouponR",
#     issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
#     degree="Degree"
# )

# 2. Calculate weighted means
age_mean = RDSmean(
    x='Age',
    data=rds_data,
    weight='WEIGHT',
    var_est='tree_uni',
    boot_n=1000,
    n_cores=4
)
print(age_mean)

# 3. Create frequency tables
sex_table = RDStable(
    x='Sex',
    data=rds_data,
    weight='WEIGHT',
    var_est='tree_uni',
    boot_n=1000
)
print(sex_table)

# 4. Run regression analysis
model = RDSlm(
    formula='Outcome_cont ~ Age + Sex + C(Race)',
    data=rds_data,
    weight='WEIGHT',
    var_est='tree_uni',
    boot_n=1000,
    n_cores=4
)
print(model)

# 4b. Run logistic regression (binary outcome) with RDSglm
logit = RDSglm(
    formula='Sex ~ Age + C(Race)',
    data=rds_data,
    weight='WEIGHT',
    var_est='tree_uni',
    boot_n=1000,
    n_cores=4
)
print(logit)

# 5. Visualize recruitment network
seeds = get_available_seeds(rds_data)
waves = get_available_waves(rds_data)

G = RDSnetgraph(
    data=rds_data,
    seed_ids=seeds[:2],
    waves=waves[:4],
    layout='Spring',
    variable='Sex',
    title='Recruitment Network by Sex',
    save_path='network.png'
)

# 6. Create geographic map (uses all waves by default)
print_map_info(rds_data, lat_column='Latitude', lon_column='Longitude')

m = RDSmap(
    data=rds_data,
    lat='Latitude',
    long='Longitude',
    seed_ids=seeds[:2],  # Uses all available waves automatically
    output_file='recruitment_map.html',
    open_browser=True
)
```

## Requirements

- Python ≥ 3.7
- pandas ≥ 1.3.0
- numpy ≥ 1.20.0
- statsmodels ≥ 0.12.0
- matplotlib ≥ 3.3.0
- networkx ≥ 2.5
- igraph ≥ 0.9.0 (python-igraph)
- folium ≥ 0.12.0 (for geographic mapping)
- scipy ≥ 1.7.0
- patsy ≥ 0.5.0

## API Reference

### Core Functions

- **`RDSdata()`** - Process RDS survey data
- **`RDSboot()`** - Bootstrap resampling for variance estimation
- **`RDSmean()`** - Calculate means with RDS adjustments
- **`RDStable()`** - Generate frequency tables
- **`RDSlm()`** - Linear regression models (numeric outcome)
- **`RDSglm()`** - Logistic regression models (binary outcome)

### Visualization Functions

- **`RDSnetgraph()`** - Create recruitment network visualizations
- **`RDSmap()`** - Generate interactive geographic maps
- **`get_available_seeds()`** - Get list of seed IDs in data
- **`get_available_waves()`** - Get list of wave numbers in data
- **`print_map_info()`** - Display mapping information summary

### Data Utilities

- **`load_toy_data()`** - Load the included example dataset
- **`get_toy_data_path()`** - Get the file path to the example dataset
- **`RDSToolsToyData`** - Pre-loaded example dataset variable

### Advanced Functions

- **`RDSBootOptimizedParallel()`** - Parallelized bootstrap (used internally)

### Bootstrap Methods

Available variance estimation methods for `var_est` parameter:

- `chain` - Bootstrap chain resampling
- `tree_uni` - Unidirectional tree resampling
- `tree_bi` - Bidirectional tree resampling

## Documentation

For comprehensive documentation and examples:
- [Full Documentation](https://rdstools-python-package.readthedocs.io/en/latest/)
- [Examples](https://rdstools-python-package.readthedocs.io/en/latest/examples.html)

## Citation

If you use RDSTools in your research, please cite:

```
Lee, S., Kim, J., & Yang, S. (2026). RDSTools (Version 1.0.0) [Python package]. https://github.com/RDSTools
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Issues and Support

If you encounter any problems or have suggestions for improvements, please open an issue on GitHub.

## Changelog

### Version 0.1.15
Further alignment with the R package. The first two items are breaking changes.
- `RDSboot` / `RDSBootOptimizedParallel`: the resample-number output column `RESAMPLE.N` is renamed to `BOOT_N`, as in R. Code that filters on `RESAMPLE.N` must be updated
- `RDSdata`: the `"drop"` option for `zero_degree` / `NA_degree` is removed, as in R; only `"mean"`, `"median"` and `"hotdeck"` are accepted
- Output labels `n_Resample` and `n_Dropped` renamed to `Resample_n` and `Dropped_n`; `RDSmean` now labels its resample-size row
- Descriptions of the `chain`, `tree_uni` and `tree_bi` bootstrap methods updated to match R (e.g. `tree_bi` starts from nodes anywhere in the recruitment chains and continues to either the seed or the last wave)
- Docstring fixes: `RDSboot` returns an `ID` column (not `RESPONDENT_ID`); `RDStable` weights affect proportions as well as SEs; `residual_boot` default stated consistently as `True`

### Version 0.1.14
Parameter names and defaults aligned with the R package. These are breaking changes: the old names no longer work.
- `resample_n` renamed to `boot_n` in `RDSmean`, `RDStable`, `RDSlm`, `RDSglm`, `RDSboot` and `RDSBootOptimizedParallel`
- `RDSboot` / `RDSBootOptimizedParallel`: `respondent_id_col`, `seed_id_col`, `seed_col`, `recruiter_id_col` renamed to `respondent_id`, `seed_id`, `seed`, `recruiter_id`
- `RDSlm` / `RDSglm`: argument order is now `(formula, data, ...)`, as in R
- `RDSlm` / `RDSglm`: `res_boot` renamed to `residual_boot` and now defaults to `True` (residual bootstrap); it is ignored for naive standard errors. Pass `residual_boot=False` for the previous case-bootstrap behaviour
- `RDSlm` / `RDSglm`: an invalid `var_est` now raises `Please specify one of the variance estimation methods: chain, tree_uni, tree_bi`
- `RDSlm` / `RDSglm`: `scale_weight` now rescales the weights before fitting for every `var_est`, not just naive; weighted naive fits with `scale_weight=True` are labelled `Naive (HC0)` (and, for `RDSlm`, `Robust (HC0) Wald F-statistic`)
- `RDSmap`: `waves` renamed to `wave` and `line_dashArray` renamed to `line_type`
- `RDSnetgraph`: `category_colors` renamed to `colors`
- Output labels `n_Data`, `n_Analysis`, `n_Iteration` renamed to `Data_n`, `Analysis_n`, `Iteration_n`

### Version 0.1.13
- `RDSlm` / `RDSglm`: weighted naive fits now report HC0 robust standard errors (and, for `RDSlm`, a robust Wald F)
- `RDSglm` treats weights as analytic weights (`var_weights`) instead of frequency weights, matching R's `glm(weights=)`
- New `scale_weight` argument (default `True`) rescales the weight to mean 1 for the naive fit

### Version 0.1.11
- `RDStable` now reports weighted proportions when a `weight` is supplied (counts stay unweighted)
- `RDStable` naive SEs match R (`n-1`; global `n` per margin for two-way); bootstrap SEs use sample SD (`ddof=1`)
- `RDSdata` preserves the original degree column under its input name, with its native dtype
- `RDSdata` raises a `ValueError` when an input column name collides with a generated column
- `RDSnetgraph` gains a `show_labels` argument (default `True`) to hide node ID labels

### Version 0.1.10
- Fixed package imports so `import RDSTools` works when installed via pip (internal module imports are now relative)
- Removed the forced matplotlib backend — plotting now works in headless environments like Google Colab and servers, and still opens interactive windows on desktop
- Replaced the deprecated `pkg_resources` with `importlib.resources` for loading the bundled toy dataset
- Toy-data loading at import no longer fails the whole import if the CSV is missing or unreadable
- Corrected `issued_coupon` to `issued_coupons` in docstring examples

### Version 0.1.7
- Split regression into `RDSlm` (linear) and `RDSglm` (logistic), mirroring R's lm/glm
- `RDSlm` now raises on a binary/categorical outcome (use `RDSglm`); `RDSglm` raises on a numeric/continuous outcome (use `RDSlm`)
- Logistic outcomes use a consistent alphabetical 0/1 coding; output states the modeled log-odds direction
- Bootstrap methods are called without the numeric suffix — `chain`, `tree_uni`, `tree_bi`
- Visualization color accessibility on gray scale.

### Version 0.1.0
- Initial release with core RDS analysis functions
- Bootstrap variance estimation with 6 resampling methods
- Parallel processing support
- Network visualization capabilities with customizable aesthetics
- Geographic mapping features with interactive controls