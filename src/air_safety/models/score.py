from __future__ import annotations

import json
import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from air_safety.features.engineer import add_derived_features


def _load_model(model_path: str):
	if model_path.endswith(".json"):
		model = XGBClassifier()
		model.load_model(model_path)
		return model
	with open(model_path, "rb") as f:
		return pickle.load(f)


def load_artifacts(artifacts_dir: str, model_file: str, preproc_file: str, feature_meta_file: str):
	model_path = model_file if os.path.isabs(model_file) else os.path.join(artifacts_dir, os.path.basename(model_file))
	preproc_path = preproc_file if os.path.isabs(preproc_file) else os.path.join(artifacts_dir, os.path.basename(preproc_file))
	feature_meta_path = feature_meta_file if os.path.isabs(feature_meta_file) else os.path.join(artifacts_dir, os.path.basename(feature_meta_file))
	model = _load_model(model_path)
	with open(preproc_path, "rb") as f:
		preproc = pickle.load(f)
	with open(feature_meta_path, "r", encoding="utf-8") as f:
		feature_meta = json.load(f)
	return model, preproc, feature_meta


def score_batch(df: pd.DataFrame, preproc, model) -> np.ndarray:
	df2 = add_derived_features(df)
	X = preproc.transform(df2)
	if hasattr(model, "predict_proba"):
		return model.predict_proba(X)[:, 1]
	# fallback if model exposes decision_function
	if hasattr(model, "decision_function"):
		s = model.decision_function(X)
		return 1 / (1 + np.exp(-s))
	raise ValueError("Model does not support probability scoring.")


