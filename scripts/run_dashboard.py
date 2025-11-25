from __future__ import annotations

import argparse

from dashboard.app import create_app


def parse_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--artifacts_dir", default=None, help="Override artifacts directory for model and data")
	return parser.parse_args()


def main():
	# The app currently reads paths from config.yaml. Override can be added if needed.
	app = create_app()
	app.run_server(debug=True, host="127.0.0.1", port=8050)


if __name__ == "__main__":
	main()


