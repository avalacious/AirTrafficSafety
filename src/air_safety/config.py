from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml


@dataclass
class PathsConfig:
	artifacts_dir: str
	synthetic_data_dir: str
	model_file: str
	preproc_file: str
	feature_meta_file: str


@dataclass
class XGBConfig:
	n_estimators: int
	max_depth: int
	learning_rate: float
	subsample: float
	colsample_bytree: float
	reg_lambda: float
	scale_pos_weight: Any


@dataclass
class LRConfig:
	C: float
	penalty: str


@dataclass
class PoissonConfig:
	alpha: float


@dataclass
class TrainingConfig:
	target: str
	test_size: float
	random_state: int
	model: str
	xgb: XGBConfig
	lr: LRConfig
	poisson: PoissonConfig


@dataclass
class ThresholdsConfig:
	risk_high: float
	risk_medium: float


@dataclass
class AppConfig:
	paths: PathsConfig
	training: TrainingConfig
	thresholds: ThresholdsConfig

	@staticmethod
	def from_yaml(path: str) -> "AppConfig":
		with open(path, "r", encoding="utf-8") as f:
			raw = yaml.safe_load(f)
		return AppConfig(
			paths=PathsConfig(**raw["paths"]),
			training=TrainingConfig(
				target=raw["training"]["target"],
				test_size=raw["training"]["test_size"],
				random_state=raw["training"]["random_state"],
				model=raw["training"]["model"],
				xgb=XGBConfig(**raw["training"]["xgb"]),
				lr=LRConfig(**raw["training"]["lr"]),
				poisson=PoissonConfig(**raw["training"]["poisson"]),
			),
			thresholds=ThresholdsConfig(**raw["thresholds"]),
		)

	def to_json(self) -> str:
		return json.dumps(self, default=lambda o: o.__dict__, indent=2)


