"""Bootstrap intervals and rank groups."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from tysirai.eval.stats import NoCommonSamples, mean_of_means_ci, rank_groups


def correct(n: int, accuracy: float, seed: int) -> list[float]:
    """`n` per-sample 0/1 values with the given accuracy, in a shuffled order."""
    k = round(n * accuracy)
    values = np.array([1.0] * k + [0.0] * (n - k))
    np.random.default_rng(seed).shuffle(values)
    return values.tolist()


def test_interval_contains_the_value_and_is_reproducible() -> None:
    data = [correct(400, 0.8, 1), correct(100, 0.5, 2)]
    value = (0.8 + 0.5) / 2  # unweighted mean over datasets
    low, high = mean_of_means_ci(data, resamples=500, seed=3)
    assert low < value < high
    assert (low, high) == mean_of_means_ci(data, resamples=500, seed=3)
    assert (low, high) != mean_of_means_ci(data, resamples=500, seed=4)


def test_interval_narrows_with_more_samples() -> None:
    small = mean_of_means_ci([correct(100, 0.7, 1)], resamples=500)
    large = mean_of_means_ci([correct(10_000, 0.7, 1)], resamples=500)
    assert large[1] - large[0] < small[1] - small[0]


def test_constant_values_give_a_point_interval() -> None:
    assert mean_of_means_ci([[1.0, 1.0], [0.0]]) == (0.5, 0.5)


def test_a_dataset_of_one_sample_is_a_fixed_value() -> None:
    data = [[1.0], correct(200, 0.5, 1)]
    low, high = mean_of_means_ci(data, resamples=300)
    assert 0.5 < low < 0.75 < high < 1.0  # the mean of 1.0 and about 0.5, with its weight


def test_empty_dataset_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        mean_of_means_ci([[1.0], []])


def test_equal_rows_share_a_group() -> None:
    row = [correct(300, 0.6, 1), correct(300, 0.4, 2)]
    assert rank_groups([row, row, row], resamples=300) == [1, 1, 1]


def test_clear_differences_give_new_groups() -> None:
    rows = [[correct(2000, a, i)] for i, a in enumerate([0.9, 0.6, 0.3])]
    assert rank_groups(rows, resamples=300) == [1, 2, 3]


def test_groups_do_not_chain() -> None:
    """B is close to A and C is close to B, but C differs from A: C starts a new group."""
    base = np.array(correct(4000, 0.5, 7))
    flip = np.flatnonzero(base == 0)

    def row(extra: int) -> list[list[float]]:
        values = base.copy()
        values[flip[:extra]] = 1.0  # the same samples, `extra` more of them correct
        return [values.tolist()]

    assert rank_groups([row(6), row(3), row(0)], resamples=1000) == [1, 1, 2]
    assert rank_groups([row(3), row(0)], resamples=1000) == [1, 1]  # B and C alone: one group


def test_rows_must_hold_the_same_samples() -> None:
    with pytest.raises(ValueError, match="same datasets"):
        rank_groups([[[1.0, 0.0]], [[1.0]]])


def test_resampled_interval_and_groups() -> None:
    import numpy as np

    from tysirai.eval.stats import resampled_ci, resampled_rank_groups

    rng = np.random.default_rng(0)
    base = rng.normal(0.8, 0.01, 1000)
    low, high = resampled_ci(base)
    assert low < 0.8 < high
    close = base - rng.normal(0.0, 0.001, 1000)  # paired: differs by noise around 0
    far = base - 0.1
    assert resampled_rank_groups([base, close, far]) == [1, 1, 2]
    with pytest.raises(ValueError, match="same resamples"):
        resampled_rank_groups([base, base[:10]])


def test_clusters_of_alike_samples_widen_the_interval() -> None:
    # 50 patients with 10 images each; the images of a patient share its value
    patients = np.repeat(np.arange(50), 10)
    values = np.repeat(np.array(correct(50, 0.6, 1)), 10)
    low, high = mean_of_means_ci([values], seed=0)
    clow, chigh = mean_of_means_ci([values], seed=0, clusters=[patients])
    assert clow <= values.mean() <= chigh
    assert (chigh - clow) > 2 * (high - low)  # about sqrt(10) wider


def test_one_cluster_per_sample_is_the_sample_bootstrap() -> None:
    values = np.array(correct(400, 0.7, 2))
    low, high = mean_of_means_ci([values], seed=0)
    clow, chigh = mean_of_means_ci([values], seed=0, clusters=[np.arange(400)])
    assert abs((chigh - clow) - (high - low)) < 0.02  # another generator, the same width


def test_clusters_none_keeps_the_sample_bootstrap() -> None:
    values = [correct(200, 0.5, 3), correct(100, 0.8, 4)]
    assert mean_of_means_ci(values, seed=0, clusters=[None, None]) == mean_of_means_ci(
        values, seed=0
    )


def test_rows_without_a_common_sample_name_the_rows() -> None:
    nan = float("nan")
    rows = [[[1.0, nan]], [[1.0, 1.0]], [[nan, 0.0]]]
    with pytest.raises(NoCommonSamples) as caught:
        rank_groups(rows, resamples=100)
    assert caught.value.rows == (0, 2) and caught.value.dataset == 0


def test_clusters_need_one_entry_per_dataset() -> None:
    with pytest.raises(ValueError, match="one cluster list"):
        mean_of_means_ci([[1.0, 0.0], [1.0]], clusters=[None])


def test_holm_rejects_in_step_down_order() -> None:
    from tysirai.eval.stats import _holm

    # m = 3: 0.01 <= 0.05/3, 0.02 <= 0.05/2, 0.04 <= 0.05/1, all rejected; 0.03 then 0.06 stops
    assert _holm([0.04, 0.01, 0.02], 0.05) == [True, True, True]
    assert _holm([0.01, 0.03, 0.06], 0.05) == [True, False, False]
    assert _holm([0.02, 0.02, 0.02], 0.05) == [False, False, False]  # 0.02 > 0.05/3


def test_holm_groups_compare_with_the_leader_of_the_group_before() -> None:
    from tysirai.eval.stats import holm_groups

    # rows 0, 1 alike; row 2 far from both; row 3 alike to row 2
    far = {(0, 1): 0.9, (0, 2): 1e-6, (0, 3): 1e-6, (1, 2): 1e-6, (2, 3): 0.9, (1, 3): 1e-6}
    asked: list[tuple[int, int]] = []

    def p_value(leader: int, i: int) -> float:
        asked.append((leader, i))
        return far[(leader, i)]

    assert holm_groups(4, p_value, 0.05) == [1, 1, 2, 2]
    assert (2, 3) in asked  # row 3 is compared with row 2, which leads its group


def test_holm_keeps_together_what_one_test_alone_would_split() -> None:
    from tysirai.eval.stats import holm_groups

    # p = 0.03 for every row against row 0: significant alone (2 rows), not after Holm (6 rows)
    assert holm_groups(2, lambda leader, i: 0.03, 0.05) == [1, 2]
    assert holm_groups(6, lambda leader, i: 0.03, 0.05) == [1] * 6


def test_holm_groups_that_cycle_keep_only_the_splits_of_every_pass() -> None:
    from tysirai.eval.stats import holm_groups

    # leaders 0, 0: rows 1 and 2 split; then leaders 0, 1: nothing splits; and back again
    p = {(0, 1): 0.03, (0, 2): 0.0, (1, 2): 0.5}
    assert holm_groups(3, lambda leader, i: p[(leader, i)], 0.05) == [1, 1, 1]


def test_bootstrap_p_value_is_two_sided() -> None:
    from tysirai.eval.stats import _p_value

    assert _p_value(np.full(100, 0.5)) == 0.0
    assert _p_value(np.array([-1.0, 1.0] * 50)) == 1.0
    assert _p_value(np.array([np.nan, np.nan])) == 1.0
