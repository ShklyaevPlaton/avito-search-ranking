"""Reproduce the Avito expected-gain ranker and package its test predictions.

Put this script beside the previous run's run_ranking.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

import run_ranking as baseline

KEYS = baseline.CANDIDATE_KEY
RANK_FEATURES = ("pctr", "price", "item_age_days", "text_query_coverage", "text_jaccard")
REFERENCE = {3: 0.294438831, 4: 0.297233956}
ITERATIONS = 180


class Logger:
    def log(self, message):
        print(message, flush=True)


def read_features(path, training, extra_text=None):
    columns = KEYS + ["day", "query", "title"] + baseline.NUM_FEATURES + baseline.CAT_FEATURES
    if training:
        columns.append("target")

    parts = []
    extra_names = []
    for chunk in pd.read_csv(
        path, usecols=columns, dtype={"day": "int8", "search_id": "string", "item_id": "string"},
        chunksize=250_000,
    ):
        query = chunk.pop("query")
        title = chunk.pop("title")
        values = baseline.compute_text_features_chunk(query, title)
        for index, name in enumerate(baseline.TEXT_FEATURES):
            chunk[name] = values[:, index]

        if extra_text is not None:
            extra_columns = extra_text(query, title)
            extra_names = list(extra_columns)
            for name, column in extra_columns.items():
                chunk[name] = column

        for name in baseline.NUM_FEATURES:
            if name not in ("pctr", "price"):
                chunk[name] = chunk[name].astype("float32")
        if training:
            chunk["target"] = chunk["target"].astype("int8")
        parts.append(chunk)

    frame = pd.concat(parts, ignore_index=True)
    del parts
    frame.sort_values("search_id", kind="stable", ignore_index=True, inplace=True)
    print(f"{path.name}: {len(frame):,} rows", flush=True)
    return frame, extra_names


def add_relative_features(frame, extra_rank_columns=()):
    grouped = frame.groupby("search_id", sort=False)
    derived = {
        "search_size": grouped["pctr"].transform("size").astype("float32"),
    }

    for name in (*RANK_FEATURES, *extra_rank_columns):
        values = frame[name].astype("float32")
        if name in ("price", "item_age_days"):
            values = np.log1p(values.where(values >= 0))
        by_search = values.groupby(frame["search_id"], sort=False)
        derived[f"{name}_rank"] = by_search.rank(pct=True).astype("float32")
        derived[f"{name}_vs_median"] = values - by_search.transform("median")
        if name in ("pctr", "text_query_coverage"):
            derived[f"{name}_vs_max"] = values - by_search.transform("max")

    derived["pctr_group_median"] = grouped["pctr"].transform("median").astype("float32")
    derived["exact_match_share"] = grouped["text_phrase_match"].transform("mean").astype("float32")
    for name, column in derived.items():
        frame[name] = column
    return list(derived)


def active_searches(frame):
    return frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)


def normalized_gain(frame):
    ideal = frame.sort_values(["search_id", "target"], ascending=[True, False], kind="stable")
    positions = ideal.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    discounted = np.where(positions <= 10, ideal["target"].to_numpy() / np.log2(positions + 1), 0.0)
    ideal_totals = pd.Series(discounted, index=ideal.index).groupby(ideal["search_id"], sort=False).sum()
    return frame["target"].to_numpy() / ideal_totals.reindex(frame["search_id"]).to_numpy()


def fit_expected_gain(train, validation, features, threads=6):
    eligible = train.loc[active_searches(train), list(dict.fromkeys([*features, "search_id", "target"]))].copy()
    inputs = validation[features].copy()
    train_category, [val_category], _ = baseline.encode_categories(
        eligible["category"], [inputs["category"]], Logger(), "expected gain"
    )
    eligible["category"] = train_category
    inputs["category"] = val_category

    params = dict(baseline.LGBM_PARAMS)
    params.pop("label_gain")
    params.pop("lambdarank_truncation_level")
    params.update(objective="cross_entropy", metric="None", n_estimators=ITERATIONS, n_jobs=threads)
    model = LGBMRegressor(**params)
    model.fit(eligible[features], normalized_gain(eligible), categorical_feature=baseline.CAT_FEATURES)
    return model.predict(inputs[features])


def get_features(path, training, extra_text=None, extra_rank_columns=()):
    frame, extra_names = read_features(path, training, extra_text)
    derived_names = add_relative_features(frame, extra_rank_columns)
    return frame, baseline.FEATURES_TEXT + derived_names + extra_names


def validate(train, features, output_dir, threads):
    results = []
    for day in (3, 4):
        fit_rows = train.loc[train["day"].lt(day)]
        validation = train.loc[train["day"].eq(day)]
        baseline.assert_disjoint_searches(fit_rows, validation, f"day {day}")
        validation = validation.loc[active_searches(validation)]
        result = validation[KEYS + ["target", "pctr"]].copy()
        result["score"] = fit_expected_gain(fit_rows, validation, features, threads)
        score, count = baseline.evaluate_ndcg_at_k(result, "score")
        result.to_csv(output_dir / f"val_day{day}_predictions.csv", index=False)
        results.append({"day": day, "ndcg_at_10": score, "active_searches": count})
        print(f"Day {day}: {score:.9f} NDCG@10 across {count:,} searches", flush=True)
    pd.DataFrame(results).to_csv(output_dir / "expect_gain_metrics.csv", index=False)


def submit(train, features, data_dir, output_dir, threads):
    test_path = data_dir / "test.csv.gz"
    packer = data_dir / "pack_submission.py"
    packed = output_dir / "submission-top10.txt"
    if packed.is_file():
        raise FileExistsError(f"Use a fresh output directory to package a new candidate: {packed}")
    test, test_features = get_features(test_path, training=False)
    if features != test_features:
        raise ValueError("Train and test feature order differs.")
    scores = fit_expected_gain(train, test, features, threads)
    if not np.isfinite(scores).all():
        raise ValueError("Test predictions contain non-finite scores.")
    output = test[KEYS].copy()
    output["score"] = scores
    csv_path = output_dir / "submission.csv"
    output.to_csv(csv_path, index=False)
    subprocess.run(
        [sys.executable, str(packer), str(csv_path), "--candidates", str(test_path), "--output", str(packed)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("validate", "submit", "both"), default="validate")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, features = get_features(args.data_dir / "train.csv.gz", training=True)
    if args.mode in ("validate", "both"):
        validate(train, features, args.output_dir, args.threads)
    if args.mode in ("submit", "both"):
        submit(train, features, args.data_dir, args.output_dir, args.threads)


if __name__ == "__main__":
    main()
