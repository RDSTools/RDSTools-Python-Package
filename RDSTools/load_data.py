"""
Utility functions for loading example datasets.
"""

import pandas as pd
from pathlib import Path


def _find_csv():
    """
    Locate RDSToolsToyData.csv, whether running from source or installed.

    Returns the path as a string, or None if it cannot be found.
    """
    # 1. Look next to this module (works for source checkouts and most installs)
    local = Path(__file__).parent / 'RDSToolsToyData.csv'
    if local.exists():
        return str(local)

    # 2. Fall back to importlib.resources for installed packages
    #    (modern replacement for the deprecated pkg_resources)
    try:
        from importlib.resources import files
        resource = files(__package__).joinpath('RDSToolsToyData.csv')
        if resource.is_file():
            return str(resource)
    except Exception:
        pass

    return None


def load_toy_data():
    """
    Load the RDSTools toy dataset.

    This is a sample dataset that can be used for testing and examples.
    It contains sample RDS data with ID numbers, coupon codes, and degree information.

    Returns
    -------
    pandas.DataFrame
        The toy dataset with the following columns:
        - ID: Respondent ID
        - CouponR: Redeemed coupon code
        - Coupon1, Coupon2, Coupon3: Issued coupon codes
        - Degree: Network size
        - Other demographic variables

    Examples
    --------
    >>> from RDSTools import load_toy_data, RDSdata
    >>>
    >>> # Load the toy dataset
    >>> toy_data = load_toy_data()
    >>> print(f"Loaded {len(toy_data)} observations")
    >>>
    >>> # Process it with RDSdata
    >>> rds_data = RDSdata(
    ...     data=toy_data,
    ...     unique_id="ID",
    ...     redeemed_coupon="CouponR",
    ...     issued_coupons=["Coupon1", "Coupon2", "Coupon3"],
    ...     degree="Degree"
    ... )
    """
    csv_path = _find_csv()
    if csv_path is None:
        raise FileNotFoundError(
            "Could not find RDSToolsToyData.csv. "
            "Make sure the CSV file is packaged with RDSTools."
        )
    return pd.read_csv(csv_path)


def get_toy_data_path():
    """
    Get the path to the toy dataset file.

    Returns
    -------
    str
        Full path to the RDSToolsToyData.csv file.

    Examples
    --------
    >>> from RDSTools import get_toy_data_path
    >>> import pandas as pd
    >>>
    >>> # Get the path and load manually
    >>> path = get_toy_data_path()
    >>> print(f"Toy data located at: {path}")
    >>> data = pd.read_csv(path)
    """
    csv_path = _find_csv()
    if csv_path is None:
        raise FileNotFoundError(
            "Could not find RDSToolsToyData.csv. "
            "Make sure the CSV file is packaged with RDSTools."
        )
    return csv_path


# For backwards compatibility with variable-style access.
# Loaded at import time; if anything goes wrong (missing or unreadable CSV),
# fall back to None rather than breaking `import RDSTools`.
try:
    RDSToolsToyData = load_toy_data()
except Exception:
    # File missing, unreadable, or malformed at import time is non-fatal.
    # Users can still call load_toy_data() explicitly to get a clear error.
    RDSToolsToyData = None