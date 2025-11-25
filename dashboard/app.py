from __future__ import annotations

import os
from typing import Dict, List, Tuple

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html
from dash import dash_table
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve

from air_safety.config import AppConfig
from air_safety.models.score import load_artifacts, score_batch
from air_safety.data.synthetic import SyntheticConfig, generate_synthetic_flight_weather
from air_safety.data.sources import fetch_opensky_states, fetch_metar
import os


def load_config() -> AppConfig:
	return AppConfig.from_yaml("config.yaml")


def load_latest_scoring_frame(artifacts_dir: str) -> pd.DataFrame:
	csv_path = os.path.join(artifacts_dir, "synthetic", "flights_weather.csv")
	if os.path.exists(csv_path):
		return pd.read_csv(csv_path)
	return pd.DataFrame()


def _feature_names_from_preproc(preproc) -> List[str]:
	try:
		return list(preproc.get_feature_names_out())
	except Exception:
		return []


def _model_feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
	names = feature_names or [f"f{i}" for i in range(getattr(model, 'n_features_in_', 0))]
	importances: Dict[str, float] = {}
	try:
		booster = model.get_booster()
		score = booster.get_score(importance_type="gain")
		# XGBoost names features like f0, f1,... which align to preprocessed order
		importances = score
	except Exception:
		if hasattr(model, "feature_importances_"):
			importances = {names[i]: float(val) for i, val in enumerate(model.feature_importances_)}
	if not importances:
		return pd.DataFrame(columns=["feature", "importance"])
	# Map fN to actual names if available
	mapped = []
	for k, v in importances.items():
		if k.startswith("f") and k[1:].isdigit() and feature_names:
			idx = int(k[1:])
			if idx < len(feature_names):
				k = feature_names[idx]
		mapped.append((k, float(v)))
	df = pd.DataFrame(mapped, columns=["feature", "importance"]).sort_values("importance", ascending=False)
	return df


def _kpi_card(title: str, value: str, color: str = "primary") -> dbc.Card:
	return dbc.Card(
		dbc.CardBody([html.Div(title, className="text-muted"), html.H4(value, className="card-title")]),
		className=f"border-{color} mb-2",
	)


def make_layout(cfg: AppConfig) -> html.Div:
	return dbc.Container(
		[
			dbc.NavbarSimple(
				brand="Air Traffic Safety - Risk Monitor",
				color="dark",
				dark=True,
				class_name="mb-3",
			),
			dbc.Row(
				[
					dbc.Col(
						[
							html.Label("High-risk threshold"),
							dcc.Slider(id="thr", min=0, max=1, step=0.01, value=cfg.thresholds.risk_high, marks=None, tooltip={"placement": "bottom", "always_visible": True}),
							html.Div(
								[
									dbc.ButtonGroup(
										[
											dbc.Button("Low 0.20", id="btn-thr-low", color="secondary", size="sm"),
											dbc.Button("Med 0.35", id="btn-thr-med", color="secondary", size="sm"),
											dbc.Button("High 0.50", id="btn-thr-high", color="secondary", size="sm"),
										],
										size="sm",
										class_name="mt-1",
									)
								]
							),
						],
						md=6,
					),
					dbc.Col(
						[
							html.Label("Refresh"),
							dbc.Checklist(
								options=[{"label": " Auto-refresh", "value": 1}],
								value=[1],
								id="auto-refresh",
								switch=True,
							),
						],
						md=6,
					),
					dcc.Interval(id="tick", interval=10000, n_intervals=0),
				],
				align="center",
			),
			html.Hr(),
			dbc.Row(
				[
					dbc.Col(id="kpi-cards", md=8),
					dbc.Col(
						[
							html.Div(id="source-badges"),
							html.Small(id="last-update", className="text-muted"),
							html.Div(id="error-banner"),
						],
						md=4,
					),
				]
			),
			html.Hr(),
			dbc.Tabs(
				[
					dbc.Tab(
						label="Distribution & Weather",
						children=[
							dbc.Row([dbc.Col(dcc.Graph(id="risk-hist"), md=6), dbc.Col(dcc.Graph(id="wx-scatter"), md=6)]),
						],
					),
					dbc.Tab(
						label="Map",
						children=[
							dbc.Row(
								[
									dbc.Col([html.Label("Search flight"), dcc.Input(id="search-flight", placeholder="callsign/icao24", style={"width": "100%"})], md=4),
								]
							),
							html.Br(),
							dcc.Loading(dcc.Graph(id="map-geo")),
						],
					),
					dbc.Tab(
						label="Evaluation",
						children=[
							html.Br(),
							dbc.Row([dbc.Col(dcc.Graph(id="pr-curve"), md=4), dbc.Col(dcc.Graph(id="roc-curve"), md=4), dbc.Col(dcc.Graph(id="cal-curve"), md=4)]),
						],
					),
					dbc.Tab(
						label="Top Flights",
						children=[
							dcc.Loading(
								dash_table.DataTable(
									id="top-table",
									page_size=10,
									sort_action="native",
									filter_action="native",
									row_selectable="single",
									cell_selectable=False,
									style_table={"overflowX": "auto"},
									style_cell={
										"fontFamily": "Segoe UI, Arial",
										"fontSize": "13px",
										"padding": "6px",
										"backgroundColor": "#111827",
										"color": "#E5E7EB",
										"border": "1px solid #1F2937",
										"whiteSpace": "normal",
										"height": "auto",
									},
									style_header={
										"fontWeight": "bold",
										"backgroundColor": "#0B1220",
										"color": "#F3F4F6",
										"border": "1px solid #1F2937",
									},
									style_data_conditional=[
										{
											"if": {"row_index": "odd"},
											"backgroundColor": "#0F172A",
										}
									],
									export_format="csv",
									export_headers="display",
									fill_width=True,
								)
							),
							dbc.Modal(
								[
									dbc.ModalHeader(dbc.ModalTitle("Flight details")),
									dbc.ModalBody(id="flight-details"),
									dbc.ModalFooter(dbc.Button("Close", id="close-modal", className="ms-auto", n_clicks=0)),
								],
								id="details-modal",
								is_open=False,
								size="lg",
							),
						],
					),
				]
			),
		],
		fluid=True,
	)


def create_app() -> dash.Dash:
	cfg = load_config()
	app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
	app.title = "Air Safety Risk"

	model, preproc, _ = load_artifacts(
		cfg.paths.artifacts_dir,
		cfg.paths.model_file,
		cfg.paths.preproc_file,
		cfg.paths.feature_meta_file,
	)
	app.layout = make_layout(cfg)

	@app.callback(
		Output("kpi-cards", "children"),
		Output("source-badges", "children"),
		Output("last-update", "children"),
		Output("error-banner", "children"),
		Output("risk-hist", "figure"),
		Output("wx-scatter", "figure"),
		Output("map-geo", "figure"),
		Output("pr-curve", "figure"),
		Output("roc-curve", "figure"),
		Output("cal-curve", "figure"),
		Output("top-table", "columns"),
		Output("top-table", "data"),
		Input("tick", "n_intervals"),
		Input("btn-thr-low", "n_clicks"),
		Input("btn-thr-med", "n_clicks"),
		Input("btn-thr-high", "n_clicks"),
		Input("thr", "value"),
		Input("search-flight", "value"),
		State("auto-refresh", "value"),
		prevent_initial_call=False,
	)
	def update_figures(_n, _n_low, _n_med, _n_high, thr, search_val, auto):
		def _empty_return(msg: str = "No data available"):
			empty = px.scatter(title=msg)
			cols = [{"name": c, "id": c} for c in ["flight_id", "risk"]]
			return dbc.Row([]), html.Div(), "", html.Div(), empty, empty, empty, empty, empty, empty, cols, []
		# Auto-refresh off: ignore tick triggers by freezing _n
		if not auto:
			_n = None
		# Adjust threshold via preset buttons
		ctx = dash.callback_context
		if ctx.triggered:
			trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
			if trigger_id == "btn-thr-low":
				thr = 0.20
			elif trigger_id == "btn-thr-med":
				thr = 0.35
			elif trigger_id == "btn-thr-high":
				thr = 0.50

		error_badge = html.Div()
		source_badges = []
		last_update = ""
		try:
			# Try real-time OpenSky fetch if enabled
			df = pd.DataFrame()
			live_dir = os.path.join(cfg.paths.artifacts_dir, "live")
			if getattr(cfg, "realtime", None) and cfg.realtime.get("use_opensky", False):
				user_env = cfg.realtime.get("username_env", "")
				pass_env = cfg.realtime.get("password_env", "")
				user = os.getenv(user_env) if user_env else None
				pw = os.getenv(pass_env) if pass_env else None
				bbox = tuple(cfg.realtime["bbox"]) if cfg.realtime.get("bbox") else None
				states = fetch_opensky_states(bbox=bbox, username=user, password=pw)
				# If region returns empty, try global as a fallback once
				if states.empty and bbox is not None:
					states = fetch_opensky_states(bbox=None, username=user, password=pw)
				if not states.empty:
					# Map OpenSky states to model feature schema
					now = pd.Timestamp.utcnow()
					departure_hour = now.hour
					is_night = int(departure_hour < 6 or departure_hour >= 20)
					flight_id = states["callsign"].fillna("").astype(str).str.strip()
					flight_id = flight_id.where(flight_id != "", states["icao24"].astype(str).str.strip())
					alt_ref = states["geoaltitude"] if "geoaltitude" in states.columns else pd.Series(index=states.index, dtype=float)
					altitude_std = states["baroaltitude"].fillna(alt_ref).fillna(10000.0).abs() % 300.0
					speed_std = (states["velocity"].fillna(0.0).abs() % 20.0)
					vertr = states["vertrate"] if "vertrate" in states.columns else states.get("vertical_rate", pd.Series(index=states.index, dtype=float))
					vertical_rate_max = vertr.fillna(0.0).abs().clip(0, 20)
					df = pd.DataFrame(
						{
							"flight_id": flight_id,
							"aircraft_age_years": 10,
							"aircraft_type": "A320",
							"route_len_km": 1500.0,
							"altitude_std": altitude_std,
							"speed_std": speed_std,
							"vertical_rate_max": vertical_rate_max,
							"engine_temp_max": 850.0,
							"fuel_flow_mean": 2500.0,
							"departure_hour": departure_hour,
							"is_night": is_night,
							"turbulence_index": 0.2,
							"storm_severity": 0.2,
							"icing_risk": 0.1,
							"wind_shear": 0.1,
							"latitude": states.get("latitude"),
							"longitude": states.get("longitude"),
						}
					)
					df = df[df["flight_id"].notna() & (df["flight_id"].astype(str).str.len() > 0)]
					df = df.drop_duplicates(subset=["flight_id"])
					source_badges.append(dbc.Badge("OpenSky", color="info", class_name="me-1"))
					last_update = f"Last update: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}"
					# Cache raw states for fallback
					try:
						os.makedirs(live_dir, exist_ok=True)
						states.to_csv(os.path.join(live_dir, "opensky_states.csv"), index=False)
						with open(os.path.join(live_dir, "opensky_last.txt"), "w", encoding="utf-8") as f:
							f.write(now.strftime("%Y-%m-%d %H:%M:%S UTC"))
					except Exception:
						pass
					# Optional METAR enrichment: derive simple hazard scalars 0-1 and blend
					try:
						if cfg.realtime.get("metar_station"):
							metar = fetch_metar(cfg.realtime.get("metar_station"), hours=2)
							if not metar.empty:
								m = metar.iloc[-1]  # latest report
								# Extract with safe defaults
								temp_c = float(m.get("temp_c", 10) or 10)
								wind_kt = float(m.get("wind_speed_kt", 8) or 8)
								gust_kt = float(m.get("wind_gust_kt", wind_kt) or wind_kt)
								vis_mi = float(m.get("visibility_statute_mi", 10) or 10)
								wxs = str(m.get("wx_string", "") or "")
								ceil_ft_agl = float(m.get("ceiling", m.get("cig_ft_agl", 10000)) or 10000)
								# Simple indices (0-1)
								turb = min(1.0, (gust_kt / 50.0))  # 0 at calm, 1 around 50kt gusts
								wind_shear_idx = min(1.0, max(0.0, (gust_kt - wind_kt) / 30.0))
								vis_idx = 1.0 - max(0.0, min(1.0, vis_mi / 10.0))
								ceil_idx = 1.0 - max(0.0, min(1.0, ceil_ft_agl / 10000.0))
								storm = max(vis_idx, ceil_idx)
								icing = 0.0
								if temp_c <= 0:
									icing = min(1.0, 0.5 + (0 - temp_c) / 10.0)
								if "SN" in wxs or "FZ" in wxs:
									icing = min(1.0, max(icing, 0.7))
								# Blend into df weather columns
								for col, val in [
									("turbulence_index", turb),
									("storm_severity", storm),
									("icing_risk", icing),
									("wind_shear", wind_shear_idx),
								]:
									if col in df.columns:
										df[col] = val
									else:
										df[col] = val
								source_badges.append(dbc.Badge(f"METAR {cfg.realtime.get('metar_station')}", color="secondary", class_name="me-1"))
					except Exception:
						pass
			# Fallback to static/synthetic if realtime not available
			if df.empty:
				# Try cached OpenSky snapshot
				try:
					cache_path = os.path.join(live_dir, "opensky_states.csv")
					if os.path.exists(cache_path):
						cache = pd.read_csv(cache_path)
						if not cache.empty:
							source_badges.append(dbc.Badge("OpenSky (cached)", color="warning", class_name="me-1"))
							# Re-map cached states to features
							now = pd.Timestamp.utcnow()
							departure_hour = now.hour
							is_night = int(departure_hour < 6 or departure_hour >= 20)
							flight_id = cache.get("callsign", pd.Series()).fillna("").astype(str).str.strip()
							flight_id = flight_id.where(flight_id != "", cache.get("icao24", pd.Series()).astype(str).str.strip())
							alt_ref = cache.get("geoaltitude", pd.Series())
							altitude_std = cache.get("baroaltitude", pd.Series()).fillna(alt_ref).fillna(10000.0).abs() % 300.0
							speed_std = (cache.get("velocity", pd.Series()).fillna(0.0).abs() % 20.0)
							vertr = cache.get("vertrate", pd.Series())
							vertical_rate_max = vertr.fillna(0.0).abs().clip(0, 20)
							df = pd.DataFrame(
								{
									"flight_id": flight_id,
									"aircraft_age_years": 10,
									"aircraft_type": "A320",
									"route_len_km": 1500.0,
									"altitude_std": altitude_std,
									"speed_std": speed_std,
									"vertical_rate_max": vertical_rate_max,
									"engine_temp_max": 850.0,
									"fuel_flow_mean": 2500.0,
									"departure_hour": departure_hour,
									"is_night": is_night,
									"turbulence_index": 0.2,
									"storm_severity": 0.2,
									"icing_risk": 0.1,
									"wind_shear": 0.1,
									"latitude": cache.get("latitude"),
									"longitude": cache.get("longitude"),
								}
							)
							df = df[df["flight_id"].notna() & (df["flight_id"].astype(str).str.len() > 0)]
							df = df.drop_duplicates(subset=["flight_id"])
							# mark stale
							try:
								with open(os.path.join(live_dir, "opensky_last.txt"), "r", encoding="utf-8") as f:
									last_update = f.read().strip() + " (cached)"
							except Exception:
								pass
				except Exception:
					pass
			if df.empty:
				df = load_latest_scoring_frame(cfg.paths.artifacts_dir)
			if df.empty:
				df = generate_synthetic_flight_weather(SyntheticConfig(num_flights=1000, seed=int(pd.Timestamp.utcnow().timestamp()) % 100000))
		except Exception as e:
			error_badge = dbc.Alert(f"Data fetch error: {e}", color="danger", dismissable=True, is_open=True)
			return _empty_return("Data fetch error")

		# Simulate real-time by sampling and applying light jitter to continuous features
		rng = np.random.default_rng(int(pd.Timestamp.utcnow().timestamp()))
		df = df.sample(n=min(800, len(df)), replace=False, random_state=None).reset_index(drop=True)
		for col, scale in [
			("turbulence_index", 0.05),
			("storm_severity", 0.05),
			("icing_risk", 0.05),
			("wind_shear", 0.05),
			("altitude_std", 10.0),
			("speed_std", 0.8),
			("vertical_rate_max", 0.5),
		]:
			if col in df.columns:
				noise = rng.normal(0.0, scale, size=len(df))
				df[col] = df[col].astype(float) + noise
				if df[col].between(0, 1).all():
					df[col] = df[col].clip(0.0, 1.0)

		features = df.drop(columns=[c for c in ["event_flag"] if c in df.columns])
		try:
			prob = score_batch(features, preproc, model)
		except Exception as e:
			error_badge = dbc.Alert(f"Scoring error: {e}", color="danger", dismissable=True, is_open=True)
			return _empty_return("Scoring error")
		df_plot = df.copy()
		df_plot["risk"] = prob

		# KPIs
		high_risk = int((df_plot["risk"] >= float(thr)).sum())
		mean_risk = float(df_plot["risk"].mean())
		kpis = []
		if "event_flag" in df_plot.columns:
			try:
				auc = roc_auc_score(df_plot["event_flag"], df_plot["risk"])
				pr_auc = average_precision_score(df_plot["event_flag"], df_plot["risk"])
				kpis = [
					dbc.Col(_kpi_card("High-risk flights", f"{high_risk}", "danger"), md=3),
					dbc.Col(_kpi_card("Mean predicted risk", f"{mean_risk:.3f}", "primary"), md=3),
					dbc.Col(_kpi_card("ROC-AUC", f"{auc:.3f}", "success"), md=3),
					dbc.Col(_kpi_card("PR-AUC", f"{pr_auc:.3f}", "info"), md=3),
				]
			except Exception:
				kpis = [
					dbc.Col(_kpi_card("High-risk flights", f"{high_risk}", "danger"), md=4),
					dbc.Col(_kpi_card("Mean predicted risk", f"{mean_risk:.3f}", "primary"), md=4),
				]
		else:
			kpis = [
				dbc.Col(_kpi_card("High-risk flights", f"{high_risk}", "danger"), md=6),
				dbc.Col(_kpi_card("Mean predicted risk", f"{mean_risk:.3f}", "primary"), md=6),
			]
		kpi_row = dbc.Row(kpis)

		# Status row (dataset/model info)
		event_rate = float(df_plot.get("event_flag", pd.Series(dtype=float)).mean()) if "event_flag" in df_plot.columns else float("nan")
		source_children = source_badges
		last_update_text = last_update
		_ = event_rate  # retained if we want to surface in future

		# Risk distribution with threshold line
		risk_hist = px.histogram(df_plot, x="risk", nbins=50, title="Predicted Risk Distribution")
		risk_hist.add_vline(x=float(thr), line_dash="dash", line_color="red", annotation_text=f"Threshold={thr:.2f}")
		risk_hist.update_layout(yaxis_title="Count", xaxis_title="Predicted risk")

		# Weather scatter, colored by risk bands
		band = pd.cut(df_plot["risk"], bins=[0.0, float(thr), 1.0], labels=["Low", "High"], include_lowest=True)
		wx_scatter = px.scatter(
			df_plot,
			x="turbulence_index",
			y="storm_severity",
			color=band.astype(str),
			title="Weather Severity vs Turbulence (colored by risk band)",
			hover_data=["flight_id", "risk", "altitude_std", "speed_std"],
			color_discrete_map={"Low": "#2ca02c", "High": "#d62728"},
		)
		wx_scatter.update_layout(legend_title="Risk band", xaxis_title="Turbulence index", yaxis_title="Storm severity")

		# Map
		map_df = df_plot.copy()
		if search_val:
			mask = map_df["flight_id"].astype(str).str.contains(str(search_val), case=False, na=False)
			# If search yields nothing, keep full set so map isn't empty
			if mask.any():
				map_df = map_df[mask]
		# If no lat/lon available, synthesize positions for visualization
		if not {"latitude", "longitude"}.issubset(map_df.columns):
			try:
				rng = np.random.default_rng(int(pd.Timestamp.utcnow().timestamp()))
				if getattr(cfg, "realtime", None) and cfg.realtime.get("bbox"):
					min_lat, max_lat, min_lon, max_lon = cfg.realtime["bbox"]
					lat = rng.uniform(min_lat, max_lat, size=len(map_df))
					lon = rng.uniform(min_lon, max_lon, size=len(map_df))
				else:
					lat = rng.uniform(-60, 60, size=len(map_df))
					lon = rng.uniform(-120, 120, size=len(map_df))
				map_df["latitude"] = lat
				map_df["longitude"] = lon
				source_badges.append(dbc.Badge("Synthetic positions", color="warning", class_name="me-1"))
			except Exception:
				pass
		if {"latitude", "longitude"}.issubset(map_df.columns):
			map_fig = px.scatter_geo(
				map_df.dropna(subset=["latitude", "longitude"]),
				lat="latitude",
				lon="longitude",
				color="risk",
				hover_name="flight_id",
				hover_data={"risk": True, "latitude": False, "longitude": False},
				color_continuous_scale="Turbo",
				title="Flight positions colored by risk",
			)
			map_fig.update_layout(geo=dict(showland=True, landcolor="#1f2937", showcountries=True, fitbounds="locations"))
		else:
			map_fig = px.scatter(title="No position data")

		# Evaluation curves if labels exist
		if "event_flag" in df_plot.columns:
			prec, rec, _ = precision_recall_curve(df_plot["event_flag"], df_plot["risk"])
			pr_fig = px.area(x=rec, y=prec, labels={"x": "Recall", "y": "Precision"}, title="Precision-Recall Curve")
			pr_fig.update_traces(mode="lines")
			fpr, tpr, _ = roc_curve(df_plot["event_flag"], df_plot["risk"])
			roc_fig = px.area(x=fpr, y=tpr, labels={"x": "FPR", "y": "TPR"}, title="ROC Curve")
			roc_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash"))
			# Simple calibration via binning
			bins = np.linspace(0, 1, 11)
			idx = np.digitize(df_plot["risk"], bins) - 1
			cal_x, cal_y = [], []
			for b in range(10):
				mask = idx == b
				if mask.any():
					cal_x.append(df_plot.loc[mask, "risk"].mean())
					cal_y.append(df_plot.loc[mask, "event_flag"].mean())
			cal_fig = go.Figure()
			cal_fig.add_scatter(x=cal_x, y=cal_y, mode="lines+markers", name="Calibration")
			cal_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash"))
			cal_fig.update_layout(title="Calibration Curve", xaxis_title="Predicted probability", yaxis_title="Observed frequency")
		else:
			empty_eval = px.scatter(title="Labels not available for evaluation")
			pr_fig = empty_eval
			roc_fig = empty_eval
			cal_fig = empty_eval

		# Top flights table
		# Build Top Flights robustly (ensure keys exist and are serializable)
		base_cols = ["flight_id", "risk"]
		opt_cols = ["turbulence_index", "storm_severity", "altitude_std", "speed_std", "is_night"]
		available = [c for c in opt_cols if c in df_plot.columns]
		show_cols = base_cols + available
		top_df = df_plot.sort_values("risk", ascending=False)[show_cols].head(20).copy()
		# Clean types for JSON serialization and visibility
		if "flight_id" in top_df.columns:
			top_df["flight_id"] = top_df["flight_id"].astype(str).replace({"None": "", "nan": ""}).str.strip()
		top_df["risk"] = top_df["risk"].astype(float).round(4).astype(str)
		for c in available:
			top_df[c] = pd.to_numeric(top_df[c], errors="coerce")
		top_df = top_df.fillna("")
		# If still empty (all blank ids), fallback to synthetic IDs
		if (top_df.get("flight_id", pd.Series(dtype=str)).astype(str).str.len() == 0).all():
			top_df["flight_id"] = [f"FL{1000+i}" for i in range(len(top_df))]
		columns = [{"name": c, "id": c} for c in top_df.columns]
		data = top_df.to_dict("records")

		# Persist latest scored for replay
		try:
			live_dir = os.path.join(cfg.paths.artifacts_dir, "live")
			os.makedirs(live_dir, exist_ok=True)
			df_plot.to_csv(os.path.join(live_dir, "latest_scored.csv"), index=False)
			top_df.to_csv(os.path.join(live_dir, "top_flights.csv"), index=False)
		except Exception:
			pass

		# Apply dark template for aviation server look
		for fig in [risk_hist, wx_scatter, map_fig, pr_fig, roc_fig, cal_fig]:
			fig.update_layout(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827", font=dict(family="Segoe UI, Arial"))

		return kpi_row, source_children, last_update_text, error_badge, risk_hist, wx_scatter, map_fig, pr_fig, roc_fig, cal_fig, columns, data

	# (Refresh rate slider removed; tick interval fixed)

	# Modal detail for selected flight
	@app.callback(
		Output("details-modal", "is_open"),
		Output("flight-details", "children"),
		Input("top-table", "selected_rows"),
		Input("top-table", "data"),
		Input("close-modal", "n_clicks"),
		State("details-modal", "is_open"),
		prevent_initial_call=False,
	)
	def show_details(selected_rows, data, close_clicks, is_open):
		if close_clicks:
			return False, ""
		if not selected_rows or not data:
			return is_open, ""
		idx = selected_rows[0]
		row = data[idx]
		items = [
			html.Div([html.B("Flight ID: "), str(row.get("flight_id", ""))]),
			html.Div([html.B("Predicted risk: "), f"{row.get('risk', '')}"]),
			html.Hr(),
			html.Div("Key features:"),
			html.Ul(
				[
					html.Li(f"Turbulence index: {row.get('turbulence_index', '')}"),
					html.Li(f"Storm severity: {row.get('storm_severity', '')}"),
					html.Li(f"Altitude std: {row.get('altitude_std', '')}"),
					html.Li(f"Speed std: {row.get('speed_std', '')}"),
					html.Li(f"Night: {row.get('is_night', '')}"),
				]
			),
		]
		return True, items

	return app


if __name__ == "__main__":
	app = create_app()
	app.run_server(debug=True, host="127.0.0.1", port=8050)


