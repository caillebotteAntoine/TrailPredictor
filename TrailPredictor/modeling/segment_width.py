"""Comparison of the segment widths by the error of the predicted times.

The error per segment cannot be compared across widths: a short segment is
noisier than a long one by construction. The out-of-fold predictions of each
width are therefore converted to times and summed on blocks that every width
can build (1 km blocks, and the whole activity truncated to the blocks common
to every width). The unit of the comparison is the activity, whose segments
are dependent over several kilometres.
"""

import logging
from collections.abc import Callable, Mapping
from typing import Literal, NamedTuple, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import config_context
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from TrailPredictor.dataset import Dataset
from TrailPredictor.features import METRES_PER_KM, window_segments
from TrailPredictor.modeling.base_model import GROUP_COLUMN
from TrailPredictor.modeling.config import MIN_SPLITS
from TrailPredictor.modeling.heart_rate import select_n_zones_one_se

logger = logging.getLogger(__name__)

BLOCK_M = 1000  # every width of SEGMENT_WIDTHS_M divides 1 km
SECONDS_PER_MINUTE = 60.0
MIN_SPEED = 1e-6  # m/s: a null or negative predicted speed would divide by 0

TimeTarget = Literal["pace", "log_pace", "speed", "log_speed"]
TIME_TARGETS: tuple[TimeTarget, ...] = get_args(TimeTarget)
ErrorMetric = Literal["finish_error", "block_error"]

FOLD_COLUMN = "fold"
WIDTH_COLUMN = "segment_width_m"
BLOCK_TIME_COLUMNS = ["activity_id", "block", "true_s", "predicted_s"]
ERROR_COLUMNS = [WIDTH_COLUMN, "activity_id", "n_blocks", "finish_error", "block_error"]


def assign_folds(
    activity_ids: npt.ArrayLike, n_splits: int, rng: np.random.Generator
) -> pd.Series:
    """Assign each activity to a cross-validation fold.

    The assignment only depends on the set of activities, not on their
    number of segments (unlike ``GroupKFold``), so the same activities fall
    in the same fold whatever the segment width: the errors of two widths are
    paired activity by activity.

    Parameters
    ----------
    activity_ids : array_like
        Activity identifiers; duplicates (one per segment) are allowed.
    n_splits : int
        Number of folds, at least 2 and at most the number of activities.
    rng : numpy.random.Generator
        Random generator shuffling the activities.

    Returns
    -------
    pandas.Series
        Fold of each activity, from 0 to ``n_splits - 1``, named ``"fold"``
        and indexed by the sorted activity ids. The folds differ in size by
        at most one activity.

    Raises
    ------
    ValueError
        If `n_splits` is below 2 or above the number of activities.

    Examples
    --------
    >>> folds = assign_folds([3, 3, 1, 2, 4], 2, np.random.default_rng(0))
    >>> folds.value_counts().sort_index().tolist()
    [2, 2]
    """
    unique_ids = np.unique(np.asarray(activity_ids))
    if not MIN_SPLITS <= n_splits <= len(unique_ids):
        raise ValueError(
            f"n_splits must be between {MIN_SPLITS} and the number of activities "
            f"({len(unique_ids)}), got {n_splits}"
        )
    folds = np.empty(len(unique_ids), dtype=np.int64)
    folds[rng.permutation(len(unique_ids))] = np.arange(len(unique_ids)) % n_splits
    return pd.Series(
        folds, index=pd.Index(unique_ids, name=GROUP_COLUMN), name=FOLD_COLUMN
    )


def segment_seconds(
    prediction: npt.ArrayLike,
    target: TimeTarget,
    segment_width_m: float,
    smearing: npt.ArrayLike = 1.0,
) -> npt.NDArray[np.float64]:
    """Convert a predicted target into the time spent on each segment.

    Parameters
    ----------
    prediction : array_like of shape (n,)
        Predicted target of each segment, in the unit of `target`: min/km for
        ``pace``, m/s for ``speed``, their natural log for the ``log_*``
        targets.
    target : {"pace", "log_pace", "speed", "log_speed"}
        Target that was predicted.
    segment_width_m : float
        Segment length, in metres.
    smearing : array_like, optional
        Multiplicative correction of the time, broadcast against
        `prediction`, e.g. the Duan factor of a log target. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        Time of each segment, in seconds, of shape (n,); NaN where
        `prediction` is NaN.

    Raises
    ------
    ValueError
        If `target` is not one of ``TIME_TARGETS``.

    See Also
    --------
    smearing_by_fold : Duan factor of a log target, per fold.

    Notes
    -----
    A predicted speed is clipped at ``MIN_SPEED``; a predicted pace is used
    as is, since the time is linear in the pace.

    Examples
    --------
    >>> segment_seconds([5.0], "pace", 200.0)
    array([60.])
    >>> segment_seconds([4.0], "speed", 200.0)
    array([50.])
    """
    if target not in TIME_TARGETS:
        raise ValueError(f"target must be one of {TIME_TARGETS}, got {target!r}")
    values = np.asarray(prediction, dtype=np.float64)
    if target.startswith("log_"):
        values = np.exp(values)
    if target.endswith("pace"):
        seconds = values * SECONDS_PER_MINUTE * segment_width_m / METRES_PER_KM
    else:
        seconds = segment_width_m / np.clip(values, MIN_SPEED, None)
    return seconds * np.asarray(smearing, dtype=np.float64)


def smearing_by_fold(
    target: pd.Series,
    prediction: pd.Series,
    row_folds: pd.Series,
    target_name: TimeTarget,
) -> pd.Series:
    """Compute the Duan smearing factor of each segment from the other folds.

    ``exp(prediction)`` of a log target is a median, which underestimates the
    mean time per segment. The factor of a segment is the mean of
    ``exp(residual)`` (``exp(-residual)`` for ``log_speed``) over the
    out-of-fold residuals of the *other* folds, so a segment never corrects
    its own prediction.

    Parameters
    ----------
    target : pandas.Series
        True target of each segment.
    prediction : pandas.Series
        Out-of-fold prediction of each segment, aligned with `target`.
    row_folds : pandas.Series
        Fold of each segment, aligned with `target`.
    target_name : {"pace", "log_pace", "speed", "log_speed"}
        Target that was predicted.

    Returns
    -------
    pandas.Series
        Factor of each segment, aligned with `target`, named ``"smearing"``:
        1.0 for the non-log targets. Missing residuals are ignored.

    See Also
    --------
    TrailPredictor.dataset.Dataset.smearing_factor : Factor of a whole dataset.

    Examples
    --------
    >>> target = pd.Series([0.0, 0.0, 0.0, 0.0])
    >>> prediction = pd.Series([0.0, 0.0, -1.0, -1.0])
    >>> folds = pd.Series([0, 0, 1, 1])
    >>> smearing_by_fold(target, prediction, folds, "log_pace").round(3).tolist()
    [2.718, 2.718, 1.0, 1.0]
    """
    if not target_name.startswith("log_"):
        return pd.Series(1.0, index=target.index, name="smearing")
    residual = target - prediction
    sign = 1.0 if target_name == "log_pace" else -1.0  # time ∝ exp(±target)
    per_fold = (
        pd.DataFrame({"term": np.exp(sign * residual), FOLD_COLUMN: row_folds})
        .dropna()
        .groupby(FOLD_COLUMN)["term"]
        .agg(["sum", "count"])
    )
    other_folds = (per_fold["sum"].sum() - per_fold["sum"]) / (
        per_fold["count"].sum() - per_fold["count"]
    )
    return row_folds.map(other_folds).rename("smearing")


def out_of_fold_predictions(
    dataset: Dataset,
    make_pipeline: Callable[[Dataset], Pipeline],
    folds: pd.Series,
    *,
    route_groups: bool = True,
) -> pd.Series:
    """Predict each segment with a pipeline trained on the other folds.

    The activity ids can be routed as ``groups`` (sklearn metadata routing)
    to every step requesting them, e.g. a ``LassoCV`` whose inner folds, used
    to tune the model, must also be grouped by activity.

    Parameters
    ----------
    dataset : Dataset
        Dataset to predict. It is not modified.
    make_pipeline : callable
        Returns an unfitted pipeline for a dataset, e.g.
        ``ModelingLasso(dataset).build_pipeline``-like factories.
    folds : pandas.Series
        Fold of each activity, as returned by `assign_folds`.
    route_groups : bool, optional
        Route the activity ids to the steps requesting them. Set it to False
        for a pipeline without such a step: sklearn rejects metadata that no
        object requests. Default is True.

    Returns
    -------
    pandas.Series
        Out-of-fold prediction of each segment, aligned with
        ``dataset.data``, named ``dataset.prediction_label``; NaN where the
        target is missing (these segments are neither trained on nor
        predicted).

    Raises
    ------
    ValueError
        If an activity of `dataset` has no fold.
    """
    data = dataset.data
    row_folds = data[GROUP_COLUMN].map(folds)
    if row_folds.isna().any():
        missing = sorted(data.loc[row_folds.isna(), GROUP_COLUMN].unique().tolist())
        raise ValueError(f"Activities without a fold: {missing}")
    known = dataset.target.notna().to_numpy()
    fold_of_row = row_folds.to_numpy(dtype=np.int64)[known]
    splits = [
        (np.flatnonzero(fold_of_row != fold), np.flatnonzero(fold_of_row == fold))
        for fold in np.unique(fold_of_row)
    ]
    # routing enabled only here, as in BaseModeling.cross_validate
    with config_context(enable_metadata_routing=True):
        predicted = cross_val_predict(
            make_pipeline(dataset),
            dataset.predictors.loc[known],
            dataset.target.loc[known],
            cv=splits,
            params={"groups": data.loc[known, GROUP_COLUMN]} if route_groups else None,
        )
    return pd.Series(
        predicted, index=data.index[known], name=dataset.prediction_label
    ).reindex(data.index)


def block_times(
    segments: pd.DataFrame, segment_width_m: float, block_m: float = BLOCK_M
) -> pd.DataFrame:
    """Sum the true and predicted times of the segments on fixed blocks.

    The last segment of each activity is dropped: it is partial, so its time
    does not match its width. A block is kept only if all its segments have
    a true and a predicted time, so a skipped segment number or a missing
    prediction never shortens a block.

    Parameters
    ----------
    segments : pandas.DataFrame
        One row per segment, with ``activity_id``, ``segment``, cumulative
        ``distance`` at the *end* of the segment (metres), ``elapsed_time``
        (Timedelta) and ``predicted_s`` (seconds) columns. It is not modified.
    segment_width_m : float
        Segment length, in metres; it must divide `block_m`.
    block_m : float, optional
        Block length, in metres. Default is ``BLOCK_M``.

    Returns
    -------
    pandas.DataFrame
        One row per complete block, with columns ``BLOCK_TIME_COLUMNS``:
        ``block`` is the index of the block in its activity (block ``k``
        starts at ``k * block_m``), ``true_s`` and ``predicted_s`` are in
        seconds.

    Raises
    ------
    ValueError
        If a column is missing, or `segment_width_m` does not divide
        `block_m`.

    See Also
    --------
    TrailPredictor.features.window_segments : Number of segments per block.
    """
    missing = {
        GROUP_COLUMN,
        "segment",
        "distance",
        "elapsed_time",
        "predicted_s",
    } - set(segments.columns)
    if missing:
        raise ValueError(f"Missing segment columns: {sorted(missing)}")
    segments_per_block = window_segments(block_m / METRES_PER_KM, segment_width_m)
    last_segment = segments.groupby(GROUP_COLUMN)["segment"].transform("max")
    start_m = np.rint(segments["distance"].to_numpy(dtype=np.float64) - segment_width_m)
    return (
        segments.assign(
            block=(start_m // block_m).astype(np.int64),
            true_s=segments["elapsed_time"].dt.total_seconds(),
        )
        .loc[lambda s: s["segment"] != last_segment]
        .dropna(subset=["true_s", "predicted_s"])
        .groupby([GROUP_COLUMN, "block"], as_index=False)
        .agg(
            true_s=("true_s", "sum"),
            predicted_s=("predicted_s", "sum"),
            n_segments=("segment", "nunique"),
        )
        .loc[lambda blocks: blocks["n_segments"] == segments_per_block]
        .loc[:, BLOCK_TIME_COLUMNS]
        .reset_index(drop=True)
    )


def out_of_fold_block_times(
    dataset: Dataset,
    make_pipeline: Callable[[Dataset], Pipeline],
    folds: pd.Series,
    block_m: float = BLOCK_M,
    *,
    route_groups: bool = True,
) -> pd.DataFrame:
    """Predict a dataset out of fold and sum the times on blocks.

    Parameters
    ----------
    dataset : Dataset
        Dataset to predict, whose target is one of ``TIME_TARGETS``. It is
        not modified.
    make_pipeline : callable
        Returns an unfitted pipeline for a dataset.
    folds : pandas.Series
        Fold of each activity, as returned by `assign_folds`.
    block_m : float, optional
        Block length, in metres. Default is ``BLOCK_M``.
    route_groups : bool, optional
        Route the activity ids to the pipeline steps requesting them, see
        `out_of_fold_predictions`. Default is True.

    Returns
    -------
    pandas.DataFrame
        One row per complete block, see `block_times`. The predicted times
        of a log target are corrected by `smearing_by_fold`.

    Raises
    ------
    ValueError
        If the target is not one of ``TIME_TARGETS``, an activity has no fold
        or the segment width does not divide `block_m`.

    See Also
    --------
    width_errors : Compare the block times of several widths.
    """
    target_name = dataset.target_name
    if target_name not in TIME_TARGETS:
        raise ValueError(f"target must be one of {TIME_TARGETS}, got {target_name!r}")
    prediction = out_of_fold_predictions(
        dataset, make_pipeline, folds, route_groups=route_groups
    )
    data = dataset.data
    smearing = smearing_by_fold(
        dataset.target, prediction, data[GROUP_COLUMN].map(folds), target_name
    )
    logger.info(
        "Segment width %g m: %d segments predicted out of fold",
        dataset.segment_width,
        prediction.notna().sum(),
    )
    return block_times(
        data.assign(
            predicted_s=segment_seconds(
                prediction, target_name, dataset.segment_width, smearing
            )
        ),
        dataset.segment_width,
        block_m,
    )


def width_errors(block_times_by_width: Mapping[float, pd.DataFrame]) -> pd.DataFrame:
    """Compute the relative time errors of each width on common blocks.

    Only the blocks present for every width are kept, so all the widths are
    evaluated on exactly the same distance of the same activities.

    Parameters
    ----------
    block_times_by_width : mapping of float to pandas.DataFrame
        Block times of each segment width (metres), as returned by
        `out_of_fold_block_times`.

    Returns
    -------
    pandas.DataFrame
        One row per width and activity with at least one common block, with
        columns ``ERROR_COLUMNS``:

        - ``n_blocks``: number of common blocks of the activity;
        - ``finish_error``: signed relative error of the time summed on the
          common blocks, ``predicted / true - 1``;
        - ``block_error``: root mean square of the relative errors of the
          blocks.

    Raises
    ------
    ValueError
        If `block_times_by_width` is empty.

    Examples
    --------
    >>> blocks = pd.DataFrame(
    ...     {"activity_id": [1, 1], "block": [0, 1], "true_s": [300.0, 300.0]}
    ... )
    >>> errors = width_errors(
    ...     {
    ...         100: blocks.assign(predicted_s=[330.0, 270.0]),
    ...         200: blocks.assign(predicted_s=[330.0, 330.0]).iloc[:1],
    ...     }
    ... )
    >>> errors[["segment_width_m", "n_blocks", "finish_error"]].round(3)
       segment_width_m  n_blocks  finish_error
    0              100         1           0.1
    1              200         1           0.1
    """
    if not block_times_by_width:
        raise ValueError("No segment width to compare")
    blocks = pd.concat(
        [
            times.assign(**{WIDTH_COLUMN: width})
            for width, times in block_times_by_width.items()
        ],
        ignore_index=True,
    )
    n_widths = blocks.groupby([GROUP_COLUMN, "block"])[WIDTH_COLUMN].transform(
        "nunique"
    )
    return (
        blocks.loc[n_widths == len(block_times_by_width)]
        .assign(
            squared_error=lambda b: (b["predicted_s"] / b["true_s"] - 1) ** 2,
        )
        .groupby([WIDTH_COLUMN, GROUP_COLUMN], as_index=False)
        .agg(
            n_blocks=("block", "size"),
            true_s=("true_s", "sum"),
            predicted_s=("predicted_s", "sum"),
            mean_squared_error=("squared_error", "mean"),
        )
        .assign(
            finish_error=lambda e: e["predicted_s"] / e["true_s"] - 1,
            block_error=lambda e: np.sqrt(e["mean_squared_error"]),
        )
        .loc[:, ERROR_COLUMNS]
    )


def summarize_width_errors(
    errors: pd.DataFrame,
    metric: ErrorMetric = "finish_error",
    reference_width: float | None = None,
) -> pd.DataFrame:
    """Summarise the absolute error of each width over the activities.

    Parameters
    ----------
    errors : pandas.DataFrame
        Errors per width and activity, as returned by `width_errors`.
    metric : {"finish_error", "block_error"}, optional
        Error to summarise; its absolute value is averaged. Default is
        ``"finish_error"``.
    reference_width : float or None, optional
        Width the others are compared with, activity by activity. Default is
        None, meaning no comparison.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``segment_width_m`` (increasing), with ``n_activities``,
        ``error`` (mean absolute error over the activities) and ``error_se``
        (its standard error) and, if `reference_width` is given,
        ``diff_vs_reference`` and ``diff_se``: mean and standard error of the
        paired difference of the absolute errors with the reference.

    Raises
    ------
    ValueError
        If `reference_width` is not one of the widths, or the widths were not
        evaluated on the same activities.
    """
    absolute = (
        errors.pivot(index=GROUP_COLUMN, columns=WIDTH_COLUMN, values=metric)
        .sort_index(axis=1)
        .abs()
    )
    if absolute.isna().any().any():
        raise ValueError("The widths were not evaluated on the same activities")
    summary = pd.DataFrame(
        {
            "n_activities": absolute.count(),
            "error": absolute.mean(),
            "error_se": absolute.sem(),
        }
    )
    if reference_width is None:
        return summary
    if reference_width not in absolute.columns:
        raise ValueError(f"Reference width {reference_width} m was not evaluated")
    difference = absolute.sub(absolute[reference_width], axis=0)
    return summary.assign(diff_vs_reference=difference.mean(), diff_se=difference.sem())


class WidthSelection(NamedTuple):
    """Segment width chosen by the one-standard-error rule.

    Attributes
    ----------
    segment_width_m : int
        Finest width whose error is below `threshold`, in metres.
    best_segment_width_m : int
        Width with the lowest error, in metres.
    threshold : float
        Lowest error plus its standard error.
    """

    segment_width_m: int
    best_segment_width_m: int
    threshold: float


def select_width_one_se(summary: pd.DataFrame) -> WidthSelection:
    """Choose the segment width with the one-standard-error rule.

    Among the widths whose error is within one standard error of the lowest
    one, the finest is kept: it gives the most detailed pace plan for the
    same accuracy.

    Parameters
    ----------
    summary : pandas.DataFrame
        Indexed by ``segment_width_m``, with ``error`` and ``error_se``
        columns, as returned by `summarize_width_errors`.

    Returns
    -------
    WidthSelection
        Chosen and best widths, and the error threshold.

    Raises
    ------
    ValueError
        If `summary` has no finite error.

    See Also
    --------
    TrailPredictor.modeling.heart_rate.select_n_zones_one_se : Same rule.

    Examples
    --------
    >>> summary = pd.DataFrame(
    ...     {"error": [0.06, 0.05, 0.07], "error_se": [0.01, 0.02, 0.01]},
    ...     index=pd.Index([100, 250, 1000], name="segment_width_m"),
    ... )
    >>> select_width_one_se(summary)
    WidthSelection(segment_width_m=100, best_segment_width_m=250, threshold=0.07)
    """
    # same rule as the number of zones: the smallest index within one SE
    selection = select_n_zones_one_se(
        summary.rename(columns={"error": "rmse", "error_se": "rmse_se"})
    )
    return WidthSelection(
        segment_width_m=selection.n_zones,
        best_segment_width_m=selection.best_n_zones,
        threshold=selection.threshold,
    )
