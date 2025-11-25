from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
	accuracy_score,
	average_precision_score,
	confusion_matrix,
	precision_recall_curve,
	precision_score,
	recall_score,
	roc_auc_score,
	roc_curve,
)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
	y_pred = (y_prob >= threshold).astype(int)
	prec = precision_score(y_true, y_pred, zero_division=0)
	rec = recall_score(y_true, y_pred, zero_division=0)
	f1 = 2 * prec * rec / (prec + rec + 1e-12)
	roc_auc = roc_auc_score(y_true, y_prob)
	pr_auc = average_precision_score(y_true, y_prob)
	acc = accuracy_score(y_true, y_pred)
	return {
		"precision": float(prec),
		"recall": float(rec),
		"f1": float(f1),
		"roc_auc": float(roc_auc),
		"pr_auc": float(pr_auc),
		"accuracy": float(acc),
	}


def curves(y_true: np.ndarray, y_prob: np.ndarray):
	fpr, tpr, roc_th = roc_curve(y_true, y_prob)
	prec, rec, pr_th = precision_recall_curve(y_true, y_prob)
	prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
	return (fpr, tpr, roc_th), (prec, rec, pr_th), (prob_true, prob_pred)


def confusion(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
	y_pred = (y_prob >= threshold).astype(int)
	cm = confusion_matrix(y_true, y_pred)
	return cm, y_pred


def pr_curve_figure(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
	prec, rec, _ = precision_recall_curve(y_true, y_prob)
	fig = px.area(x=rec, y=prec, labels={"x": "Recall", "y": "Precision"}, title="Precision-Recall Curve")
	fig.update_traces(mode="lines")
	return fig


def roc_curve_figure(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
	fpr, tpr, _ = roc_curve(y_true, y_prob)
	fig = go.Figure()
	fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
	fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
	fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
	return fig


def calibration_figure(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
	prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
	fig = go.Figure()
	fig.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Calibration"))
	fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash")))
	fig.update_layout(title="Calibration Curve", xaxis_title="Predicted probability", yaxis_title="Observed frequency")
	return fig


