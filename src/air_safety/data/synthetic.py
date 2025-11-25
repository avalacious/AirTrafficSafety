from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
	num_flights: int = 8000
	seed: int = 42
	event_rate: float = 0.02  # ~2% rare events


def generate_synthetic_flight_weather(config: SyntheticConfig) -> pd.DataFrame:
	rng = np.random.default_rng(config.seed)
	num = config.num_flights

	# Flight-level identifiers and basic params
	flight_ids = np.arange(100000, 100000 + num)
	aircraft_age_years = rng.integers(0, 25, size=num)
	aircraft_type = rng.choice(["A320", "B737", "A350", "B787"], size=num, p=[0.4, 0.4, 0.1, 0.1])
	route_len_km = rng.normal(1500, 500, size=num).clip(200, 5000)

	# Telemetry aggregates
	altitude_std = rng.gamma(shape=2.0, scale=200.0, size=num)  # meters
	speed_std = rng.gamma(shape=2.0, scale=8.0, size=num)  # m/s
	vertical_rate_max = rng.normal(8.0, 3.0, size=num).clip(0, 20)
	engine_temp_max = rng.normal(850, 40, size=num)
	fuel_flow_mean = rng.normal(2500, 400, size=num).clip(1200, 4000)
	departure_hour = rng.integers(0, 24, size=num)
	is_night = (departure_hour < 6) | (departure_hour >= 20)

	# Weather aggregates
	turbulence_index = rng.beta(2, 8, size=num)  # 0-1
	storm_severity = rng.beta(1.5, 6, size=num)  # 0-1
	icing_risk = rng.beta(1.3, 7, size=num)
	wind_shear = rng.beta(1.1, 5.5, size=num)

	# Base logit for event probability
	logit = (
		-4.0
		+ 0.004 * altitude_std
		+ 0.06 * speed_std
		+ 0.08 * vertical_rate_max
		+ 2.0 * turbulence_index
		+ 2.2 * storm_severity
		+ 1.2 * icing_risk
		+ 1.8 * wind_shear
		+ 0.02 * (aircraft_age_years - 10)
		+ 0.0002 * (engine_temp_max - 820)
		+ 0.0002 * (fuel_flow_mean - 2400)
		+ 0.2 * is_night.astype(float)
	)

	# Calibrate to approximate target event rate
	prob = 1 / (1 + np.exp(-logit))
	scale = (config.event_rate / (prob.mean() + 1e-9)).clip(0.01, 100.0)
	prob_cal = np.clip(prob * scale, 1e-6, 1 - 1e-6)
	event_flag = rng.binomial(1, prob_cal)

	df = pd.DataFrame(
		{
			"flight_id": flight_ids,
			"aircraft_age_years": aircraft_age_years,
			"aircraft_type": aircraft_type,
			"route_len_km": route_len_km,
			"altitude_std": altitude_std,
			"speed_std": speed_std,
			"vertical_rate_max": vertical_rate_max,
			"engine_temp_max": engine_temp_max,
			"fuel_flow_mean": fuel_flow_mean,
			"departure_hour": departure_hour,
			"is_night": is_night.astype(int),
			"turbulence_index": turbulence_index,
			"storm_severity": storm_severity,
			"icing_risk": icing_risk,
			"wind_shear": wind_shear,
			"event_flag": event_flag,
		}
	)
	return df


def save_synthetic_dataset(df: pd.DataFrame, out_dir: str) -> Tuple[str, str]:
	os.makedirs(out_dir, exist_ok=True)
	data_file = os.path.join(out_dir, "flights_weather.csv")
	df.to_csv(data_file, index=False)
	return data_file, out_dir


