from __future__ import annotations

import json
import os
import pickle
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV

from air_safety.features.engineer import add_derived_features, build_preprocessor
from air_safety.utils.metrics import classification_metrics


def _calc_scale_pos_weight(y: np.ndarray) -> float:
	num_pos = float((y == 1).sum())
	num_neg = float((y == 0).sum())
	return max(num_neg / max(num_pos, 1.0), 1.0)


def split_and_prepare(
	df: pd.DataFrame,
	target: str,
	test_size: float,
	random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
	df = add_derived_features(df)
	train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[target])
	return train_df, test_df


def train_model(
	df: pd.DataFrame,
	target: str,
	model_type: str,
	model_params: Dict,
	test_size: float,
	random_state: int,
	use_smote: bool = False,
	calibrate: bool = False,
) -> Tuple[object, Dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	train_df, test_df = split_and_prepare(df, target, test_size, random_state)
	preproc, feature_meta = build_preprocessor(train_df, target)

	X_train = preproc.fit_transform(train_df.drop(columns=[target]))
	y_train = train_df[target].to_numpy()
	X_test = preproc.transform(test_df.drop(columns=[target]))
	y_test = test_df[target].to_numpy()

	if model_type == "xgb":
		scale_pos_weight = model_params.get("scale_pos_weight", "auto")
		if scale_pos_weight == "auto":
			scale_pos_weight = _calc_scale_pos_weight(y_train)
		model = XGBClassifier(
			n_estimators=model_params.get("n_estimators", 400),
			max_depth=model_params.get("max_depth", 5),
			learning_rate=model_params.get("learning_rate", 0.05),
			subsample=model_params.get("subsample", 0.9),
			colsample_bytree=model_params.get("colsample_bytree", 0.9),
			reg_lambda=model_params.get("reg_lambda", 1.0),
			objective="binary:logistic",
			eval_metric="aucpr",
			verbose=False,
			scale_pos_weight=scale_pos_weight,
			n_jobs=0,
			random_state=random_state,
		)
	elif model_type == "lr":
		class_weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
		model = LogisticRegression(
			C=model_params.get("C", 1.0),
			penalty=model_params.get("penalty", "l2"),
			solver="liblinear",
			class_weight={0: class_weights[0], 1: class_weights[1]},
			max_iter=1000,
			random_state=random_state,
		)
	else:
		raise ValueError(f"Unsupported model_type: {model_type}")

	if use_smote:
		sm = SMOTE(random_state=random_state)
		X_train, y_train = sm.fit_resample(X_train, y_train)

	# Fit model (optionally with probability calibration)
	if calibrate:
		method = "isotonic" if model_type == "xgb" else "sigmoid"
		cal = CalibratedClassifierCV(base_estimator=model, method=method, cv=3)
		cal.fit(X_train, y_train)
		model = cal
	else:
		model.fit(X_train, y_train)
	y_train_prob = model.predict_proba(X_train)[:, 1]
	y_test_prob = model.predict_proba(X_test)[:, 1]

	meta = {
		"feature_meta": feature_meta,
		"preprocessor": preproc,
		"target": target,
		"model_type": model_type,
	}
	return model, meta, y_train, y_train_prob, y_test, y_test_prob


def save_artifacts(
	model: object,
	meta: Dict,
	artifacts_dir: str,
	model_file: str,
	preproc_file: str,
	feature_meta_file: str,
) -> None:
	os.makedirs(artifacts_dir, exist_ok=True)
	# Model
	if hasattr(model, "save_model"):
		model.save_model(model_file)
	else:
		with open(model_file, "wb") as f:
			pickle.dump(model, f)
	# Preprocessor
	with open(preproc_file, "wb") as f:
		pickle.dump(meta["preprocessor"], f)
	# Feature meta
	with open(feature_meta_file, "w", encoding="utf-8") as f:
		json.dump(meta["feature_meta"], f, indent=2)


