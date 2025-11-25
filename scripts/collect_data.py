from __future__ import annotations

import argparse
import os

from air_safety.config import AppConfig
from air_safety.data.sources import fetch_metar, fetch_opensky_states, save_dataframe


def parse_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--bbox", nargs=4, type=float, default=None, help="min_lat max_lat min_lon max_lon")
	parser.add_argument("--opensky_user", default=None)
	parser.add_argument("--opensky_pass", default=None)
	parser.add_argument("--metar_station", default=None, help="Airport code like KJFK")
	parser.add_argument("--out_dir", default=None)
	return parser.parse_args()


def main():
	args = parse_args()
	cfg = AppConfig.from_yaml("config.yaml")
	out_dir = args.out_dir or os.path.join(cfg.paths.artifacts_dir, "external")
	os.makedirs(out_dir, exist_ok=True)

	# OpenSky states
	try:
		df_states = fetch_opensky_states(tuple(args.bbox) if args.bbox else None, args.opensky_user, args.opensky_pass)
		p = save_dataframe(df_states, os.path.join(out_dir, "opensky_states.csv"))
		print(f"Saved {len(df_states)} OpenSky states to {p}")
	except Exception as e:
		print(f"OpenSky fetch failed: {e}")

	# METAR
	if args.metar_station:
		try:
			df_metar = fetch_metar(args.metar_station, hours=2)
			p = save_dataframe(df_metar, os.path.join(out_dir, f"metar_{args.metar_station}.csv"))
			print(f"Saved {len(df_metar)} METAR reports to {p}")
		except Exception as e:
			print(f"METAR fetch failed: {e}")


if __name__ == "__main__":
	main()


