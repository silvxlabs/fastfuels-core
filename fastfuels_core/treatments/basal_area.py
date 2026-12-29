# Core imports
from __future__ import annotations
import warnings

# Internal imports
from fastfuels_core.treatments.base import ThinningDirection

# External imports
import numpy as np
from pandas import DataFrame, Series


def _basal_area(diameter: Series) -> Series:
    """Basal area of each tree in m², from its diameter in cm."""
    return diameter**2 * (np.pi / 40_000)


class DirectionalThinToStandBasalArea:
    """
    Thinning treatment to limit the stand basal area.

    Parameters
    ----------
    target : float
        Target basal area for thinning, in square meters (m²).
    direction : ThinningDirection
        Direction of thinning, either 'below' or 'above'. By default, 'below'.

    Methods
    -------
    apply(trees: DataFrame, dia_column_name: str = "DIA") -> DataFrame
        Apply the basal area limit thinning to the DataFrame of trees.
    """

    def __init__(
        self, target: float, direction: ThinningDirection = ThinningDirection.BELOW
    ) -> None:
        self.target = target
        self.direction = direction

    def apply(self, trees: DataFrame, dia_column_name: str = "DIA") -> DataFrame:
        """
        Apply the basal area limit thinning to the DataFrame of trees.

        Parameters
        ----------
        trees : DataFrame
            DataFrame containing tree data.
        dia_column_name : str, optional
            Name of the diameter column in the DataFrame, by default "DIA".
            The diameter values should be in centimeters (cm).

        Returns
        -------
        DataFrame
            DataFrame after applying the basal area limit thinning.

        Raises
        ------
        ValueError
            If the thinning direction is invalid.
        """
        df = trees.copy()

        if _basal_area(df[dia_column_name]).sum() <= self.target:
            return df

        # Stable sorts keep equal-diameter trees in input order; the default
        # quicksort's tie order is implementation-defined, so which of them
        # are kept could differ from one machine to another.
        if self.direction == ThinningDirection.BELOW:
            df.sort_values(
                by=dia_column_name, ascending=False, kind="stable", inplace=True
            )
        elif self.direction == ThinningDirection.ABOVE:
            df.sort_values(
                by=dia_column_name, ascending=True, kind="stable", inplace=True
            )
        else:
            raise ValueError("Invalid thinning direction. Use 'below' or 'above'.")

        # Computed from the sorted trees, so the running sum follows their order
        df = df[_basal_area(df[dia_column_name]).cumsum() <= self.target]

        assert isinstance(df, DataFrame), "Resulting object is not a DataFrame"

        return df


class ProportionalThinToBasalArea:
    """
    Proportional thinning treatment to reach a target basal area.

    Parameters
    ----------
    target : float
        Target basal area for thinning, in square meters (m²).

    Methods
    -------
    apply(trees: DataFrame, dia_column_name: str = "DIA") -> DataFrame
        Apply the proportional thinning to reach the target basal area.
    """

    def __init__(self, target: float) -> None:
        self.target = target

    def apply(self, trees: DataFrame, dia_column_name: str = "DIA") -> DataFrame:
        """
        Apply the proportional thinning to reach the target basal area.

        Parameters
        ----------
        trees : DataFrame
            DataFrame containing tree data.
        dia_column_name : str, optional
            Name of the diameter column in the DataFrame, by default "DIA".
            The diameter values should be in centimeters (cm).

        Returns
        -------
        DataFrame
            DataFrame after applying the proportional thinning to the target basal area.

        Warns
        -----
        RuntimeWarning
            If the resulting basal area is still above the target after thinning.
        """
        df = trees.copy()

        total_basal_area = _basal_area(df[dia_column_name]).sum()

        if total_basal_area <= self.target:
            return df

        proportion_to_remove = 1 - (self.target / total_basal_area)
        remove = np.random.rand(len(df)) < proportion_to_remove
        df = df[~remove]

        result_ba = _basal_area(df[dia_column_name]).sum()
        if result_ba > self.target:
            warnings.warn(
                f"Resulting basal area ({result_ba:.4f} m²) is still above the target ({self.target:.4f} m²) "
                f"after proportional thinning. Difference: {result_ba - self.target:.4f} m²",
                RuntimeWarning,
            )

        assert isinstance(df, DataFrame), "Resulting object is not a DataFrame"

        return df
