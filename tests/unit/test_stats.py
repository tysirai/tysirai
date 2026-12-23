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
