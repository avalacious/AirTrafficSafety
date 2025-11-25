from __future__ import annotations

import datetime as dt
from typing import Dict, Optional, Sequence

import pandas as pd
import requests


def fetch_opensky_states(
	bbox: Optional[tuple[float, float, float, float]] = None,
	username: Optional[str] = None,
	password: Optional[str] = None,
) -> pd.DataFrame:
	"""
	Fetch current aircraft states from OpenSky REST API and return a robustly parsed DataFrame.
	Handles both 17- and 18-field responses (optional 'category' at index 17).
	"""
	url = "https://opensky-network.org/api/states/all"
	params: Dict[str, float] = {}
	if bbox:
		min_lat, max_lat, min_lon, max_lon = bbox
		params.update({"lamin": min_lat, "lamax": max_lat, "lomin": min_lon, "lomax": max_lon})
	auth = (username, password) if username and password else None
	r = requests.get(url, params=params, auth=auth, timeout=30)
	r.raise_for_status()
	payload = r.json()
	states: Sequence[Sequence] = payload.get("states", []) or []
	parsed_rows = []
	for s in states:
		# According to OpenSky: 0:icao24,1:callsign,2:origin_country,3:time_position,4:last_contact,5:longitude,
		# 6:latitude,7:baro_altitude,8:on_ground,9:velocity,10:true_track,11:vertical_rate,12:sensors,13:geo_altitude,
		# 14:squawk,15:spi,16:position_source, 17:category (optional)
		row = {
			"icao24": safe_get(s, 0),
			"callsign": safe_get(s, 1),
			"origin_country": safe_get(s, 2),
			"time_position": safe_get(s, 3),
			"last_contact": safe_get(s, 4),
			"longitude": safe_get(s, 5),
			"latitude": safe_get(s, 6),
			"baroaltitude": safe_get(s, 7),
			"on_ground": safe_get(s, 8),
			"velocity": safe_get(s, 9),
			"true_track": safe_get(s, 10),
			"vertical_rate": safe_get(s, 11),
			"sensors": safe_get(s, 12),
			"geoaltitude": safe_get(s, 13),
			"squawk": safe_get(s, 14),
			"spi": safe_get(s, 15),
			"position_source": safe_get(s, 16),
			"category": safe_get(s, 17) if len(s) > 17 else None,
		}
		parsed_rows.append(row)
	df = pd.DataFrame(parsed_rows)
	# Normalize names expected by downstream
	df = df.rename(columns={"true_track": "heading", "vertical_rate": "vertrate"})
	df["time"] = pd.to_datetime(payload.get("time", int(dt.datetime.utcnow().timestamp())), unit="s", utc=True)
	return df


def safe_get(seq: Sequence, idx: int):
	try:
		return seq[idx]
	except Exception:
		return None


def fetch_metar(station: str, hours: int = 2) -> pd.DataFrame:
	"""
	Fetch recent METAR reports for an airport station (e.g., 'KJFK') from NOAA Aviation Weather Center.
	"""
	base = "https://aviationweather.gov/api/data/metar"
	params = {"ids": station, "format": "json", "hours": str(hours)}
	r = requests.get(base, params=params, timeout=30)
	r.raise_for_status()
	data = r.json()
	df = pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame()
	return df


def save_dataframe(df: pd.DataFrame, out_path: str) -> str:
	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	df.to_csv(out_path, index=False)
	return out_path


