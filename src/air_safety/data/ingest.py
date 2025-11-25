from __future__ import annotations

from typing import Optional

import pandas as pd


def load_dataset(csv_path: str) -> pd.DataFrame:
	"""
	Load a prepared dataset with both telemetry features and target label.
	"""
	df = pd.read_csv(csv_path)
	return df


def merge_sources(
	telemetry_df: pd.DataFrame,
	weather_df: pd.DataFrame,
	key_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
	"""
	Example placeholder to show multi-source merge that you can adapt to your schemas.
	"""
	if key_columns is None:
		key_columns = ["flight_id"]
	merged = telemetry_df.merge(weather_df, on=key_columns, how="left")
	return merged


