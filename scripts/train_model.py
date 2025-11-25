from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from air_safety.config import AppConfig
from air_safety.data.ingest import load_dataset
from air_safety.data.synthetic import SyntheticConfig, generate_synthetic_flight_weather, save_synthetic_dataset
from air_safety.models.train import save_artifacts, train_model
from air_safety.utils.metrics import classification_metrics, pr_curve_figure, roc_curve_figure, calibration_figure


def parse_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--config", default="config.yaml")
	parser.add_argument("--csv", default=None, help="Path to CSV with features + target")
	parser.add_argument("--model", default=None, choices=["xgb", "lr"])
	parser.add_argument("--output_dir", default=None)
	parser.add_argument("--generate_synthetic", action="store_true")
	parser.add_argument("--use_smote", action="store_true")
	parser.add_argument("--no_calibrate", action="store_true")
	return parser.parse_args()


def main():
	args = parse_args()
	cfg = AppConfig.from_yaml(args.config)

	if args.output_dir:
		cfg.paths.artifacts_dir = args.output_dir
	os.makedirs(cfg.paths.artifacts_dir, exist_ok=True)

	if args.generate_synthetic:
		df_syn = generate_synthetic_flight_weather(SyntheticConfig())
		save_synthetic_dataset(df_syn, cfg.paths.synthetic_data_dir)

	if args.csv:
		df = load_dataset(args.csv)
	else:
		df_path = os.path.join(cfg.paths.synthetic_data_dir, "flights_weather.csv")
		if not os.path.exists(df_path):
			df_syn = generate_synthetic_flight_weather(SyntheticConfig())
			save_synthetic_dataset(df_syn, cfg.paths.synthetic_data_dir)
		df = load_dataset(df_path)

	model_type = args.model or cfg.training.model
	model_params = {
		"xgb": cfg.training.xgb.__dict__,
		"lr": cfg.training.lr.__dict__,
	}[model_type]

	model, meta, y_tr, p_tr, y_te, p_te = train_model(
		df=df,
		target=cfg.training.target,
		model_type=model_type,
		model_params=model_params,
		test_size=cfg.training.test_size,
		random_state=cfg.training.random_state,
		use_smote=args.use_smote,
		calibrate=(cfg.training.calibrate and not args.no_calibrate),
	)

	mtr_train = classification_metrics(y_tr, p_tr, threshold=0.5)
	mtr_test = classification_metrics(y_te, p_te, threshold=0.5)
	print("Train:", json.dumps(mtr_train, indent=2))
	print("Test :", json.dumps(mtr_test, indent=2))

	# Save evaluation figures as HTML
	pr_fig = pr_curve_figure(y_te, p_te)
	pr_fig.write_html(os.path.join(cfg.paths.artifacts_dir, "pr_curve.html"), include_plotlyjs="cdn")
	roc_fig = roc_curve_figure(y_te, p_te)
	roc_fig.write_html(os.path.join(cfg.paths.artifacts_dir, "roc_curve.html"), include_plotlyjs="cdn")
	cal_fig = calibration_figure(y_te, p_te)
	cal_fig.write_html(os.path.join(cfg.paths.artifacts_dir, "calibration_curve.html"), include_plotlyjs="cdn")

	save_artifacts(
		model=model,
		meta=meta,
		artifacts_dir=cfg.paths.artifacts_dir,
		model_file=cfg.paths.model_file,
		preproc_file=cfg.paths.preproc_file,
		feature_meta_file=cfg.paths.feature_meta_file,
	)
	print(f"Artifacts saved to: {cfg.paths.artifacts_dir}")


if __name__ == "__main__":
	main()


