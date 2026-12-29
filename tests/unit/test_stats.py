"""Bootstrap intervals and rank groups."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import binomtest

pytest.importorskip("scipy")

from tysirai.eval.stats import NoCommonSamples, mean_of_means_ci, proportion_ci, rank_groups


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
    values = [0.8, 0.8, 0.7]
    assert resampled_rank_groups(values, [base, close, far]) == [1, 1, 2]
    with pytest.raises(ValueError, match="same resamples"):
        resampled_rank_groups([0.8, 0.8], [base, base[:10]])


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


def simulated(truth: list[float], sim: int, n: int = 300) -> tuple[list[list[Any]], np.ndarray]:
    """Rows of a board, best score first, of models with the accuracies `truth` that agree with
    correlation 0.5; and the true accuracy of each row."""
    from statistics import NormalDist

    rng = np.random.default_rng([sim, 756])
    limits = np.array([NormalDist().inv_cdf(p) for p in truth])[:, None]
    rows = []
    for _ in range(2):  # two test sets
        z = (rng.standard_normal(n) + rng.standard_normal((len(truth), n))) / np.sqrt(2)
        rows.append((z < limits).astype(float))
    order = np.argsort(-(rows[0].mean(axis=1) + rows[1].mean(axis=1)), kind="stable")
    return [[d[i] for d in rows] for i in order], np.asarray(truth)[order]


def test_equal_models_are_split_at_the_stated_rate() -> None:
    """#756: the first row is the best of 30 equal ones, chosen by the scores that are tested.
    The rule before split 29% of such boards; the level is 5% (8% with a third of the samples)."""
    boards = (simulated([0.8] * 30, sim, n=900)[0] for sim in range(200))
    split = [max(rank_groups(rows, resamples=500)) > 1 for rows in boards]
    assert 0.01 <= np.mean(split) <= 0.09


def test_real_levels_are_found() -> None:
    """#756: the rule before went round in a loop on such boards, and lost the levels."""
    truth = [0.9] * 5 + [0.8] * 5 + [0.7] * 5
    for sim in range(10):
        rows, level = simulated(truth, sim, n=1000)
        groups = np.array(rank_groups(rows, resamples=500))
        assert [set(groups[level == p]) for p in (0.9, 0.8, 0.7)] == [{1}, {2}, {3}]


def test_the_resampled_rule_is_the_same_rule() -> None:
    from tysirai.eval.stats import resampled_rank_groups

    rows = [[d] for d, _ in simulated([0.85, 0.8, 0.8, 0.7], 1)[0]]
    draws = np.random.default_rng(0).multinomial(300, np.full(300, 1 / 300), size=1000)
    on = [draws @ r[0] / 300 for r in rows]
    values = [float(r[0].mean()) for r in rows]
    order = np.argsort(values)[::-1]
    assert rank_groups([rows[i] for i in order]) == resampled_rank_groups(
        [values[i] for i in order], [on[i] for i in order]
    )


def test_missing_values_leave_a_sample_out_of_its_pairs_only() -> None:
    rows, _ = simulated([0.9, 0.8, 0.6], 3)
    whole = rank_groups(rows)
    for row in rows[:2]:
        row[0] = np.where(np.arange(300) < 9, np.nan, row[0])
    assert rank_groups(rows) == whole
    assert rank_groups(rows, clusters=[np.arange(300) // 2, None])[0] == 1


def test_too_few_resamples_claim_nothing() -> None:
    rows = [[correct(2000, a, i)] for i, a in enumerate([0.9, 0.3])]
    assert rank_groups(rows, resamples=10) == [1, 1]  # p is at least 1/11
    assert rank_groups([]) == [] and rank_groups(rows[:1]) == [1]


def test_rank_groups_refuse_bad_weights_and_values() -> None:
    from tysirai.eval.stats import resampled_rank_groups

    rows = [[correct(50, a, i), correct(50, a, i)] for i, a in enumerate([0.9, 0.3])]
    for weights in ([2.0, -1.0], [0.0, 0.0], [1.0]):
        with pytest.raises(ValueError, match="one positive weight per dataset"):
            rank_groups(rows, weights=weights)
    with pytest.raises(ValueError, match="must be finite"):
        resampled_rank_groups([0.9, 0.3], [np.array([0.9, np.nan]), np.array([0.3, 0.3])])


def test_a_board_needs_enough_resamples_for_its_confidence() -> None:
    from tysirai.runs.leaderboard.spec import Statistics

    Statistics(confidence=0.99, resamples=100)
    with pytest.raises(ValueError, match="cannot separate rows"):
        Statistics(confidence=0.995, resamples=100)


def test_bootstrap_p_value_is_two_sided() -> None:
    from tysirai.eval.stats import _p_value

    assert _p_value(np.full(100, 0.5)) == pytest.approx(2 / 101)  # never 0
    assert _p_value(np.array([-1.0] * 3 + [1.0] * 97)) == pytest.approx(2 * 4 / 101)
    assert _p_value(np.array([np.nan] + [1.0] * 99)) == pytest.approx(2 / 100)  # valid ones only
    assert _p_value(np.array([-1.0, 1.0] * 50)) == 1.0
    assert _p_value(np.array([np.nan, np.nan])) == 1.0


def test_rows_are_drawn_one_by_one_or_by_whole_clusters() -> None:
    from tysirai.eval.stats import row_resamples

    one = list(row_resamples(5, None, 3, np.random.default_rng(0)))
    rng = np.random.default_rng(0)
    assert all(np.array_equal(r, rng.integers(0, 5, 5)) for r in one)  # the draws of before
    clusters = np.array([1, 0, 1, 2, 0])
    for rows in row_resamples(5, clusters, 50, np.random.default_rng(0)):
        counts = np.bincount(rows, minlength=5)
        assert counts[0] == counts[2] and counts[1] == counts[4]  # a cluster is drawn whole
        assert counts[0] + counts[1] + counts[3] == 3
    with pytest.raises(ValueError, match="one cluster number per sample"):
        next(row_resamples(4, clusters, 1, np.random.default_rng(0)))


def test_the_intervals_of_a_run_follow_the_clusters() -> None:
    from tysirai.eval.metrics.classification import score_binary
    from tysirai.eval.metrics.multiclass import score_multiclass
    from tysirai.eval.metrics.multilabel import score_multilabel

    rng = np.random.default_rng(0)
    patient = np.repeat(np.arange(30), 12)
    label = np.arange(30)[patient] % 2
    right = (rng.random(30) < 0.8)[patient]  # a patient is right or wrong as a whole
    pred = np.where(right, label, 1 - label)

    def intervals(clusters: np.ndarray | None) -> list[tuple[float, float] | None]:
        found = [
            score_binary([*pred.tolist()], [*label.tolist()], metrics=["f1"], clusters=clusters),
            score_multiclass(np.eye(2)[pred].tolist(), label.tolist(), k=2, metrics=["accuracy"],
                             primary="accuracy", clusters=clusters),
            score_multilabel(pred[:, None].tolist(), label[:, None].tolist(), names=["a"],
                             metrics=["auroc_mean"], resamples=200, clusters=clusters),
        ]  # fmt: skip
        return [x.interval for x in found]

    single, whole = intervals(None), intervals(patient)
    for a, b in zip(single, whole, strict=True):
        assert a is not None and b is not None
        assert (b[1] - b[0]) / (a[1] - a[0]) == pytest.approx(12**0.5, rel=0.25)
    for a, b in zip(single, intervals(np.arange(360)), strict=True):  # one sample per cluster
        assert a is not None and b is not None
        assert b[1] - b[0] == pytest.approx(a[1] - a[0], rel=0.15)
    assert intervals(np.zeros(360, int)) == [None, None, None]  # one patient says nothing


def test_samples_of_two_datasets_are_drawn_once() -> None:
    from types import SimpleNamespace

    from tysirai.eval.stats import Shared, _cluster_draws, dataset_clusters

    folders = [(8, 9), (0, 1), (2, 3), (3, 4), (4, 5)]  # the splits of the age protocols
    entries: list[Any] = [
        SimpleNamespace(name=f"split{i}", dataset="lab/Age@v1", splits=[f"f{a}", f"f{b}"])
        for i, (a, b) in enumerate(folders)
    ]
    per = 400
    error = np.random.default_rng(0).random((10, per))
    data = [np.concatenate([error[a], error[b]]) for a, b in folders]
    ids = [[f"{f}/{i}" for f in pair for i in range(per)] for pair in folders]
    none: list[Any] = [None] * 5
    found = dataset_clusters(entries, none, ids.__getitem__)
    assert found is not None and found[0] is None and found[1] is None
    assert all(isinstance(c, Shared) and c.size == 4 * per and c.key == 2 for c in found[2:])
    assert np.array_equal(found[2].ids[per:], found[3].ids[:per])  # folder 3, the same numbers

    apart = _cluster_draws(data, none, None, 4000, 0)
    once = _cluster_draws(data, found, None, 4000, 0)
    assert once.std() / apart.std() == pytest.approx(1.4**0.5, rel=0.05)
    rows = [data, [d + 0.01 for d in data], [1 - d for d in data]]
    assert rank_groups(rows, clusters=found) == [1, 2, 2]

    # a dataset read twice says nothing more than once
    same = dataset_clusters(entries[:1] * 2, [None, None], lambda d: ids[0])
    twice = _cluster_draws([data[0]] * 2, same or [], None, 50, 0)
    assert twice == pytest.approx(_cluster_draws(data[:1], (same or [])[:1], None, 50, 0))
    assert dataset_clusters(entries[:3], none[:3], ids.__getitem__) is None  # nothing is shared


@pytest.mark.parametrize(("right", "n"), [(60, 60), (0, 7), (57, 60), (450, 1000)])
def test_a_proportion_has_the_exact_interval_of_scipy(right: int, n: int) -> None:
    values = np.arange(n) < right
    found = proportion_ci(values)
    assert found is not None and found[0] < found[1]
    assert found == pytest.approx(tuple(binomtest(right, n).proportion_ci(method="exact")))
    assert proportion_ci(values, np.arange(n)) == found  # clusters of one sample
    assert proportion_ci([*values, np.nan]) == found


def test_a_proportion_with_clusters_agrees_with_the_r_package_survey() -> None:
    sizes, right = [5, 1, 8, 3, 6, 4, 2, 7], [5, 1, 7, 3, 3, 4, 2, 6]
    values = np.concatenate([np.arange(n) < r for n, r in zip(sizes, right, strict=True)])
    people = np.repeat(np.arange(8), sizes)
    # survey 4.5: confint(svyciprop(~x, svydesign(ids=~g, weights=~1), method="beta"))
    assert proportion_ci(values, people) == pytest.approx(
        (0.61269688497645, 0.97733668332394), abs=1e-9
    )
    # no error: n**2 / sum(size**2) samples; one cluster: no interval
    size = 36**2 / sum(n**2 for n in sizes)
    assert proportion_ci(np.ones(36), people) == pytest.approx((0.025 ** (1 / size), 1.0))
    assert proportion_ci(np.ones(5), np.zeros(5)) is None
    with pytest.raises(ValueError, match="0 or 1"):
        proportion_ci([0.5, 1.0])


def test_a_high_accuracy_of_few_patients_is_held_more_often_than_by_the_bootstrap() -> None:
    rng = np.random.default_rng(0)
    people, true, times = np.repeat(np.arange(45), 12), 0.98, 150
    exact = percentile = 0
    for seed in range(times):
        values = (rng.random(540) < rng.beta(true * 7 / 3, (1 - true) * 7 / 3, 45)[people]) * 1.0
        low, high = proportion_ci(values, people) or (0.0, 0.0)
        exact += low <= true <= high
        low, high = mean_of_means_ci([values], resamples=300, seed=seed, clusters=[people])
        percentile += low <= true <= high
    assert exact / times > 0.85 > percentile / times


def test_the_run_and_the_boards_give_one_interval_for_accuracy() -> None:
    from tysirai.eval.metrics.multiclass import score_multiclass

    right = np.arange(20) < 17
    probs = [[0.9, 0.1] if r else [0.1, 0.9] for r in right]
    people = np.repeat(np.arange(10), 2)
    args: Any = {"k": 2, "metrics": ["accuracy"], "primary": "accuracy"}
    found = score_multiclass(probs, [0] * 20, clusters=people, **args)
    assert found.interval == proportion_ci(right, people)
