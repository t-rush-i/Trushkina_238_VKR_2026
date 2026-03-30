from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


BASE_URL = "https://raw.githubusercontent.com/waico/SKAB/master/data"
DEFAULT_FILES = {
    "valve1": [1, 2],
    "valve2": [1, 2, 3, 4],
    "other": [1, 2],
}
LABEL_COLUMNS = ["anomaly", "changepoint"]


@dataclass(frozen=True)
class DatasetSplit:
    train_sources: list[str]
    test_sources: list[str]


DEFAULT_SPLIT = DatasetSplit(
    train_sources=["valve1/1", "valve1/2", "other/1"],
    test_sources=["valve2/1", "valve2/2", "valve2/3", "valve2/4", "other/2"],
)


def load_skab_file(folder: str, file_id: int, base_url: str = BASE_URL) -> pd.DataFrame:
    url = f"{base_url}/{folder}/{file_id}.csv"
    df = pd.read_csv(url, sep=";")
    df["source"] = f"{folder}/{file_id}"
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def load_skab_dataset(
    files_by_folder: dict[str, list[int]] | None = None,
    base_url: str = BASE_URL,
) -> pd.DataFrame:
    files_by_folder = files_by_folder or DEFAULT_FILES
    parts: list[pd.DataFrame] = []
    for folder, file_ids in files_by_folder.items():
        for file_id in file_ids:
            parts.append(load_skab_file(folder, file_id, base_url=base_url))

    df = pd.concat(parts, ignore_index=True)
    return df.sort_values(["source", "datetime"]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"datetime", "source", *LABEL_COLUMNS}
    return [col for col in df.columns if col not in excluded]


def split_by_source(df: pd.DataFrame, split: DatasetSplit = DEFAULT_SPLIT) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[df["source"].isin(split.train_sources)].copy()
    test_df = df[df["source"].isin(split.test_sources)].copy()
    return train_df, test_df

