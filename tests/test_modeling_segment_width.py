"""Tests for :mod:`TrailPredictor.modeling.segment_width`."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from conftest import LASSO_N_ACTIVITIES, LASSO_N_SEGMENTS, SEED, SegmentsFactory
from sklearn import get_config
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from TrailPredictor.dataset import Dataset
from TrailPredictor.modeling.lasso import LassoConfig, ModelingLasso
from TrailPredictor.modeling.segment_width import (
    BLOCK_TIME_COLUMNS,
    ERROR_COLUMNS,
    WidthSelection,
    assign_folds,
    block_times,
    out_of_fold_block_times,
    out_of_fold_predictions,
    segment_seconds,
    select_width_one_se,
    smearing_by_fold,
    summarize_width_errors,
    width_errors,
)

N_SPLITS = 3  # two of the six lasso_data activities per fold
WIDTH_M = 250.0
PACE = 5.0  # min/km
PACE_SPEED = 1000.0 / 60.0 / PACE  # m/s
PACE_SECONDS = 75.0  # 250 m at 5 min/km


def make_linear_pipeline(dataset: Dataset) -> Pipeline:
    return Pipeline(
        [("preprocess", dataset.get_preprocess()), ("regression", LinearRegression())]
    )


@pytest.fixture
def lasso_dataset(lasso_data: pd.DataFrame) -> Dataset:
    return Dataset(lasso_data)


@pytest.fixture
def folds(lasso_dataset: Dataset) -> pd.Series:
    return assign_folds(
        lasso_dataset.data["activity_id"], N_SPLITS, np.random.default_rng(SEED)
    )


@pytest.fixture
def make_timed_segments(
    make_segments: SegmentsFactory,
    make_dataset: Callable[[dict[int, pd.DataFrame]], pd.DataFrame],
) -> Callable[[int], pd.DataFrame]:
    """Return a builder of 250 m activities predicted at their true time."""

    def _make(n_segments: int) -> pd.DataFrame:
        activity = make_segments(
            np.zeros(n_segments), segment_width=WIDTH_M, speed=PACE_SPEED
        )
        segments = make_dataset({1: activity, 2: activity})
        return segments.assign(predicted_s=segments["elapsed_time"].dt.total_seconds())

    return _make


def blocks(
    activity_ids: list[int], block_ids: list[int], true_s: list[float]
) -> pd.DataFrame:
    return pd.DataFrame(
        {"activity_id": activity_ids, "block": block_ids, "true_s": true_s}
    )


# --- assign_folds


def test_assign_folds_balances_the_activities() -> None:
    folds = assign_folds(np.repeat(np.arange(7), 3), 3, np.random.default_rng(SEED))

    assert folds.index.tolist() == list(range(7))
    assert sorted(folds.value_counts().tolist()) == [2, 2, 3]


def test_assign_folds_ignores_the_number_of_segments() -> None:
    few = assign_folds([1, 2, 3, 4], 2, np.random.default_rng(SEED))
    many = assign_folds([4, 1, 1, 1, 2, 3, 3], 2, np.random.default_rng(SEED))

    pd.testing.assert_series_equal(few, many)


@pytest.mark.parametrize("n_splits", [1, 5])
def test_assign_folds_rejects_invalid_n_splits(n_splits: int) -> None:
    with pytest.raises(ValueError, match="n_splits must be between"):
        assign_folds([1, 2, 3, 4], n_splits, np.random.default_rng(SEED))


# --- segment_seconds


@pytest.mark.parametrize(
    ("target", "prediction"),
    [
        ("pace", PACE),
        ("log_pace", np.log(PACE)),
        ("speed", PACE_SPEED),
        ("log_speed", np.log(PACE_SPEED)),
    ],
)
def test_segment_seconds_converts_every_target(target, prediction: float) -> None:
    np.testing.assert_allclose(
        segment_seconds([prediction], target, WIDTH_M), [PACE_SECONDS]
    )


def test_segment_seconds_applies_smearing_and_keeps_missing_values() -> None:
    np.testing.assert_allclose(
        segment_seconds([PACE, np.nan], "pace", WIDTH_M, smearing=[2.0, 2.0]),
        [2 * PACE_SECONDS, np.nan],
    )


def test_segment_seconds_clips_non_positive_speeds() -> None:
    assert np.isfinite(segment_seconds([0.0, -1.0], "speed", WIDTH_M)).all()


def test_segment_seconds_rejects_other_targets() -> None:
    with pytest.raises(ValueError, match="target must be one of"):
        segment_seconds([1.0], "accel_pace", WIDTH_M)  # type: ignore[arg-type]


# --- smearing_by_fold


def test_smearing_by_fold_is_one_for_non_log_targets() -> None:
    target = pd.Series([1.0, 2.0])

    smearing = smearing_by_fold(target, target + 1, pd.Series([0, 1]), "pace")

    assert smearing.tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    ("target_name", "expected"),
    [("log_pace", [np.e, np.e, 1.0, 1.0]), ("log_speed", [1 / np.e, 1 / np.e, 1, 1])],
)
def test_smearing_by_fold_uses_the_other_folds(target_name, expected) -> None:
    target = pd.Series([0.0, 0.0, 0.0, 0.0, np.nan])
    prediction = pd.Series([0.0, 0.0, -1.0, -1.0, 0.0])  # residual 1 in fold 1
    row_folds = pd.Series([0, 0, 1, 1, 1])

    smearing = smearing_by_fold(target, prediction, row_folds, target_name)

    np.testing.assert_allclose(smearing.iloc[:4], expected)


# --- out_of_fold_predictions


def test_out_of_fold_predictions_train_on_the_other_folds(
    lasso_dataset: Dataset, folds: pd.Series
) -> None:
    prediction = out_of_fold_predictions(
        lasso_dataset, make_linear_pipeline, folds, route_groups=False
    )

    in_fold = lasso_dataset.data["activity_id"].map(folds) == 0
    pipeline = make_linear_pipeline(lasso_dataset).fit(
        lasso_dataset.predictors.loc[~in_fold], lasso_dataset.target.loc[~in_fold]
    )
    np.testing.assert_allclose(
        prediction.loc[in_fold],
        pipeline.predict(lasso_dataset.predictors.loc[in_fold]),
    )
    assert prediction.name == lasso_dataset.prediction_label


def test_out_of_fold_predictions_skip_missing_targets(
    lasso_data: pd.DataFrame, folds: pd.Series
) -> None:
    dataset = Dataset(
        lasso_data.assign(speed=lasso_data["speed"].mask(lambda s: s.index == 3, 0.0))
    )

    prediction = out_of_fold_predictions(
        dataset, make_linear_pipeline, folds, route_groups=False
    )

    assert prediction.isna().tolist() == (dataset.data.index == 3).tolist()


def test_out_of_fold_predictions_route_groups_to_the_lasso(
    lasso_dataset: Dataset, folds: pd.Series
) -> None:
    config = LassoConfig(n_splits=N_SPLITS, inner_n_splits=2, n_alphas=10)

    prediction = out_of_fold_predictions(
        lasso_dataset,
        lambda dataset: ModelingLasso(dataset, config).build_pipeline(dataset),
        folds,
    )

    assert prediction.notna().all()


def test_out_of_fold_predictions_need_a_fold_for_every_activity(
    lasso_dataset: Dataset, folds: pd.Series
) -> None:
    with pytest.raises(ValueError, match=r"Activities without a fold: \[0\]"):
        out_of_fold_predictions(
            lasso_dataset, make_linear_pipeline, folds.drop(0), route_groups=False
        )


def test_out_of_fold_predictions_leave_routing_disabled(
    lasso_dataset: Dataset, folds: pd.Series
) -> None:
    out_of_fold_predictions(
        lasso_dataset, make_linear_pipeline, folds, route_groups=False
    )

    assert not get_config()["enable_metadata_routing"]


# --- block_times


def test_block_times_sum_complete_blocks(make_timed_segments) -> None:
    # 9 segments of 250 m: the last (partial) one is dropped, 2 full blocks
    segments = make_timed_segments(9).assign(
        predicted_s=lambda s: s["predicted_s"] * 1.1
    )

    times = block_times(segments, WIDTH_M)

    assert list(times.columns) == BLOCK_TIME_COLUMNS
    assert times[["activity_id", "block"]].values.tolist() == [
        [1, 0],
        [1, 1],
        [2, 0],
        [2, 1],
    ]
    np.testing.assert_allclose(times["true_s"], 4 * PACE_SECONDS)
    np.testing.assert_allclose(times["predicted_s"], 4 * PACE_SECONDS * 1.1)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda s: s.drop(index=1),  # skipped segment number
        lambda s: s.assign(predicted_s=s["predicted_s"].mask(s.index == 1)),
    ],
)
def test_block_times_drop_incomplete_blocks(make_timed_segments, corrupt) -> None:
    times = block_times(corrupt(make_timed_segments(9)), WIDTH_M)

    assert times[["activity_id", "block"]].values.tolist() == [[1, 1], [2, 0], [2, 1]]


def test_block_times_reject_widths_not_dividing_the_block(make_timed_segments) -> None:
    with pytest.raises(ValueError, match="does not divide the 1 km window"):
        block_times(make_timed_segments(9), 300.0)


def test_block_times_reject_missing_columns(make_timed_segments) -> None:
    with pytest.raises(ValueError, match=r"Missing segment columns: \['predicted_s'\]"):
        block_times(make_timed_segments(9).drop(columns="predicted_s"), WIDTH_M)


# --- out_of_fold_block_times


def test_out_of_fold_block_times_cover_the_complete_blocks(
    lasso_dataset: Dataset, folds: pd.Series
) -> None:
    times = out_of_fold_block_times(
        lasso_dataset, make_linear_pipeline, folds, route_groups=False
    )

    # 1 km segments: one block per segment, the last one of each activity dropped
    assert len(times) == LASSO_N_ACTIVITIES * (LASSO_N_SEGMENTS - 1)
    assert (times["predicted_s"] > 0).all()


def test_out_of_fold_block_times_reject_other_targets(
    lasso_dataset: Dataset, folds: pd.Series
) -> None:
    with pytest.raises(ValueError, match="target must be one of"):
        out_of_fold_block_times(
            lasso_dataset.with_target("accel_pace"), make_linear_pipeline, folds
        )


# --- width_errors


def test_width_errors_keep_the_common_blocks() -> None:
    fine = blocks([1, 1, 2], [0, 1, 0], [300.0, 300.0, 400.0]).assign(
        predicted_s=[330.0, 240.0, 400.0]
    )
    coarse = blocks([1, 2, 2], [0, 0, 1], [300.0, 400.0, 400.0]).assign(
        predicted_s=[270.0, 440.0, 400.0]
    )

    errors = width_errors({100: fine, 1000: coarse})

    assert list(errors.columns) == ERROR_COLUMNS
    assert errors[["segment_width_m", "activity_id", "n_blocks"]].values.tolist() == [
        [100, 1, 1],
        [100, 2, 1],
        [1000, 1, 1],
        [1000, 2, 1],
    ]
    np.testing.assert_allclose(errors["finish_error"], [0.1, 0.0, -0.1, 0.1])


def test_width_errors_block_error_is_the_rms_of_the_blocks() -> None:
    times = blocks([1, 1], [0, 1], [300.0, 300.0]).assign(predicted_s=[330.0, 240.0])

    errors = width_errors({100: times})

    np.testing.assert_allclose(errors["finish_error"], [-0.05])
    np.testing.assert_allclose(errors["block_error"], [np.sqrt((0.1**2 + 0.2**2) / 2)])


def test_width_errors_reject_no_width() -> None:
    with pytest.raises(ValueError, match="No segment width"):
        width_errors({})


# --- summarize_width_errors


@pytest.fixture
def errors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_width_m": [100, 100, 100, 250, 250, 250],
            "activity_id": [1, 2, 3, 1, 2, 3],
            "finish_error": [0.1, -0.2, 0.3, 0.1, 0.1, -0.1],
        }
    )


def test_summarize_width_errors_average_absolute_errors(errors) -> None:
    summary = summarize_width_errors(errors, reference_width=250)

    assert summary.index.tolist() == [100, 250]
    assert summary["n_activities"].tolist() == [3, 3]
    np.testing.assert_allclose(summary["error"], [0.2, 0.1])
    np.testing.assert_allclose(summary["error_se"], [0.1 / np.sqrt(3), 0.0], atol=1e-12)
    np.testing.assert_allclose(summary["diff_vs_reference"], [0.1, 0.0])
    np.testing.assert_allclose(summary["diff_se"], [0.1 / np.sqrt(3), 0.0], atol=1e-12)


def test_summarize_width_errors_without_reference(errors) -> None:
    assert "diff_vs_reference" not in summarize_width_errors(errors).columns


def test_summarize_width_errors_reject_unknown_reference(errors) -> None:
    with pytest.raises(ValueError, match="Reference width 500 m"):
        summarize_width_errors(errors, reference_width=500)


def test_summarize_width_errors_reject_unpaired_activities(errors) -> None:
    with pytest.raises(ValueError, match="same activities"):
        summarize_width_errors(errors.iloc[:-1])


# --- select_width_one_se


def test_select_width_one_se_takes_the_finest_width_within_one_se() -> None:
    summary = pd.DataFrame(
        {"error": [0.09, 0.06, 0.05, 0.07], "error_se": [0.01, 0.01, 0.015, 0.01]},
        index=pd.Index([100, 200, 500, 1000], name="segment_width_m"),
    )

    selection = select_width_one_se(summary)

    assert selection == WidthSelection(200, 500, pytest.approx(0.065))
