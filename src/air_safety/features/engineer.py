from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def select_feature_columns(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str], List[str]]:
	numeric_cols = [
		"aircraft_age_years",
		"route_len_km",
		"altitude_std",
		"speed_std",
		"vertical_rate_max",
		"engine_temp_max",
		"fuel_flow_mean",
		"departure_hour",
		"turbulence_index",
		"storm_severity",
		"icing_risk",
		"wind_shear",
	]
	binary_cols = ["is_night"]
	categorical_cols = ["aircraft_type"]
	cols = [c for c in numeric_cols + binary_cols + categorical_cols if c in df.columns and c != target]
	return [c for c in numeric_cols if c in cols], [c for c in binary_cols if c in cols], [c for c in categorical_cols if c in cols]


def build_preprocessor(
	df: pd.DataFrame,
	target: str,
) -> Tuple[ColumnTransformer, Dict[str, List[str]]]:
	num_cols, bin_cols, cat_cols = select_feature_columns(df, target)

	transformer = ColumnTransformer(
		transformers=[
			("num", StandardScaler(with_mean=True, with_std=True), num_cols),
			("bin", "passthrough", bin_cols),
			("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
		],
		remainder="drop",
	)
	meta = {"numeric": num_cols, "binary": bin_cols, "categorical": cat_cols}
	return transformer, meta


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
	out = df.copy()
	# simple engineered ratios and interaction terms
	if {"altitude_std", "route_len_km"}.issubset(out.columns):
		out["altitude_std_per_km"] = out["altitude_std"] / (out["route_len_km"] + 1e-3)
	if {"speed_std", "vertical_rate_max"}.issubset(out.columns):
		out["speed_var_x_vert"] = out["speed_std"] * out["vertical_rate_max"]
	if {"turbulence_index", "storm_severity"}.issubset(out.columns):
		out["wx_combined"] = out["turbulence_index"] + out["storm_severity"]
	return out


