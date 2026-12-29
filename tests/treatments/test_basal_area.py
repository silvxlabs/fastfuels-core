"""Tests for the two basal-area treatments in
:mod:`fastfuels_core.treatments.basal_area`.

The order of equal-diameter trees in the directional thin is tested in
:mod:`tests.treatments.test_tree_density`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fastfuels_core.treatments import (
    DirectionalThinToStandBasalArea,
    ProportionalThinToBasalArea,
    ThinningDirection,
)

BELOW = ThinningDirection.BELOW
ABOVE = ThinningDirection.ABOVE

# Basal area of a tree 1 cm in diameter, in m². Multiply by the diameter
# squared to get the basal area of any other tree.
UNIT_BA = np.pi / 40_000

# More than the basal area of every stand below, so no tree is removed.
ABOVE_THE_STAND = 1_000.0

TREATMENTS = [
    pytest.param(lambda t: DirectionalThinToStandBasalArea(t, BELOW), id="below"),
    pytest.param(lambda t: DirectionalThinToStandBasalArea(t, ABOVE), id="above"),
    pytest.param(ProportionalThinToBasalArea, id="proportional"),
]


def stand(n: int = 100) -> pd.DataFrame:
    """A stand of ``n`` distinct trees in no particular diameter order."""
    diameters = np.random.default_rng(0).permutation(np.linspace(5.0, 50.0, n))
    return pd.DataFrame({"TREE": np.arange(n), "DIA": diameters, "SPECIES": "PSME"})


def half_of(trees: pd.DataFrame) -> float:
    """Half the basal area of the stand, in m²."""
    return UNIT_BA * (trees["DIA"] ** 2).sum() / 2


@pytest.mark.parametrize("treatment", TREATMENTS)
# Half the basal area is not a hard limit for the proportional thin.
@pytest.mark.filterwarnings("ignore:Resulting basal area:RuntimeWarning")
class TestColumns:
    """The result has the columns of the input, and their values."""

    def test_a_stand_under_the_target_is_returned_unchanged(self, treatment):
        trees = stand()
        out = treatment(ABOVE_THE_STAND).apply(trees)
        pd.testing.assert_frame_equal(out, trees)

    def test_a_thinned_stand_has_the_input_columns(self, treatment):
        trees = stand()
        out = treatment(half_of(trees)).apply(trees)
        assert 0 < len(out) < len(trees)
        assert list(out.columns) == list(trees.columns)

    @pytest.mark.parametrize("name", ["BA", "BA_CUMSUM", "remove"])
    @pytest.mark.parametrize("thinned", [False, True])
    def test_an_input_column_keeps_its_values(self, treatment, name, thinned):
        trees = stand()
        trees.insert(1, name, trees["TREE"] + 1000)
        target = half_of(trees) if thinned else ABOVE_THE_STAND
        out = treatment(target).apply(trees)
        assert (len(out) < len(trees)) == thinned
        # TREE is also the index label, so it finds each kept input row.
        pd.testing.assert_frame_equal(out, trees.loc[out["TREE"]])

    def test_the_input_is_not_modified(self, treatment):
        trees = stand()
        before = trees.copy()
        treatment(half_of(trees)).apply(trees)
        pd.testing.assert_frame_equal(trees, before)


class TestDirectionalThin:
    """Trees are kept in diameter order while their running basal area
    fits in the target."""

    @pytest.mark.parametrize(
        "direction, kept", [(BELOW, [40.0, 30.0]), (ABOVE, [10.0, 20.0, 30.0])]
    )
    def test_it_keeps_the_trees_that_fit(self, direction, kept):
        trees = pd.DataFrame({"DIA": [20.0, 40.0, 10.0, 30.0]})
        target = UNIT_BA * sum(d**2 for d in kept) + 1e-9
        out = DirectionalThinToStandBasalArea(target, direction).apply(trees)
        assert list(out["DIA"]) == kept

    def test_duplicate_index_labels_do_not_change_the_trees_kept(self):
        trees = stand()
        target = half_of(trees)
        expected = DirectionalThinToStandBasalArea(target).apply(trees)
        repeated = trees.set_axis(np.repeat(np.arange(50), 2))
        out = DirectionalThinToStandBasalArea(target).apply(repeated)
        assert list(out["TREE"]) == list(expected["TREE"])

    def test_a_tree_without_a_diameter_is_removed_when_the_stand_is_thinned(self):
        trees = pd.DataFrame({"DIA": [30.0, np.nan, 20.0, 10.0]})
        target = UNIT_BA * (30**2 + 20**2) + 1e-9
        out = DirectionalThinToStandBasalArea(target).apply(trees)
        assert list(out["DIA"]) == [30.0, 20.0]

    def test_an_unknown_direction_raises(self):
        trees = stand()
        with pytest.raises(ValueError, match="thinning direction"):
            DirectionalThinToStandBasalArea(half_of(trees), "sideways").apply(trees)


class TestProportionalThin:
    @pytest.mark.filterwarnings("ignore:Resulting basal area:RuntimeWarning")
    def test_each_tree_takes_one_draw_in_input_order(self):
        """The same seed must keep the same trees from release to release."""
        trees = stand().rename(columns={"DIA": "dbh"})
        target = 0.3 * UNIT_BA * (trees["dbh"] ** 2).sum()
        np.random.seed(155)
        expected = trees[np.random.rand(len(trees)) >= 0.7]
        np.random.seed(155)
        out = ProportionalThinToBasalArea(target).apply(trees, dia_column_name="dbh")
        pd.testing.assert_frame_equal(out, expected)

    def test_it_warns_when_the_result_is_above_the_target(self):
        # The target is so close to the tree's own basal area that the
        # chance to remove the tree is one in a million.
        trees = pd.DataFrame({"DIA": [30.0]})
        target = UNIT_BA * 30**2 * (1 - 1e-6)
        np.random.seed(0)
        with pytest.warns(RuntimeWarning, match="still above the target"):
            out = ProportionalThinToBasalArea(target).apply(trees)
        assert len(out) == 1
