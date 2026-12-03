"""Portable inference, with no dependency on the original research directory."""
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import hashlib
import json

import numpy as np
from scipy.interpolate import BSpline, RegularGridInterpolator

ROOM_TZ = ZoneInfo("America/New_York")
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


class InputError(ValueError):
    """Invalid or unsupported prediction input."""


def quadratic_ease(t):
    t = np.clip(t, 0, 1)
    return np.where(t <= .5, 2*t*t, 1-2*(1-t)**2)


def sensor_light_field(x, k01, k02, k04):
    """Original column-light prior: K01 (6,3), K02 (0,2), K04 (7,0)."""
    result = 1500 + (max(k02, 1500)-1500)*(1-np.clip(x, 0, 3)/3)**2
    for lo, hi, v0, v1 in [(3, 4, 1500, .85*k01), (4, 6, .85*k01, k01), (6, 7, k01, k04)]:
        result = np.where((x > lo) & (x <= hi), v0+(v1-v0)*quadratic_ease((x-lo)/(hi-lo)), result)
    return np.where(x > 7, k04-.15*k04*(np.clip((x-7)/4, 0, 1)**2), result)


def doorway_shape(x, y):
    g = np.exp(-.5*(((x-.5)/.55)**2 + ((y-2)/.8)**2))
    support = np.maximum(1-(np.clip(x, 0, 3)/3)**2, 0)**2
    return g*support/np.exp(-.5*(.5/.55)**2)


class RoomGAM:
    def __init__(self, artifact_dir=None):
        directory = Path(artifact_dir) if artifact_dir else ARTIFACTS
        self.metadata = json.loads((directory / "metadata.json").read_text())
        path = directory / "weights.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.metadata["weights_sha256"]:
            raise ValueError("Model weights checksum mismatch")
        with np.load(path, allow_pickle=False) as z:
            self.beta = z["beta"].copy()
            self.covariance = z["covariance"].copy()
            self.smearing = float(z["smearing"])
            self.door_amplitudes = z["door_amplitudes"].copy()
            self.base_variance = RegularGridInterpolator((z["noise_y"], z["noise_x"]), z["base_variance"])
        if self.beta.shape != (116,) or self.covariance.shape != (116, 116):
            raise ValueError("Unexpected model dimensions")
        self.bases = {}
        for name, spec in self.metadata["bases"].items():
            spline = BSpline(spec["knots"], np.eye(spec["size"]), spec["degree"], extrapolate=False)
            self.bases[name] = (spline, np.asarray(spec["center"]), spec["domain"])

    def _basis(self, name, values):
        spline, center, (lo, hi) = self.bases[name]
        return spline(np.clip(values, lo, hi)) - center

    def design(self, light, hour, x, y, weekend):
        light, hour, x, y, weekend = np.broadcast_arrays(light, hour, x, y, weekend)
        l = self._basis("light", light.ravel())
        h = self._basis("hour", hour.ravel())
        bx = self._basis("x", x.ravel())
        by = self._basis("y", y.ravel())
        xy = np.einsum("ni,nj->nij", bx, by).reshape(len(l), -1)
        lh = np.einsum("ni,nj->nij", l, h).reshape(len(l), -1)
        return np.column_stack([np.ones(len(l)), weekend.ravel(), l, h, bx, by, xy, lh])

    def predict_points(self, light, hour, x, y, weekend):
        """Core GAM prediction before the fixed-doorway policy; values stay unshifted."""
        design = self.design(light, hour, x, y, weekend)
        raw_eta = design @ self.beta
        transformed = np.exp(np.clip(raw_eta, -15, 12))*self.smearing
        prediction = np.maximum(transformed-1, 0)
        gradient = design*(transformed*((transformed > 1) & (raw_eta > -15) & (raw_eta < 12)))[:, None]
        fit_variance = np.maximum(np.einsum("ij,jk,ik->i", gradient, self.covariance, gradient), 0)
        return prediction, fit_variance

    @staticmethod
    def _timestamp(value):
        if value is None:
            value = datetime.now(timezone.utc)
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise InputError("timestamp must be ISO 8601 with a timezone offset") from exc
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise InputError("timestamp needs a timezone, e.g. 2026-11-23T13:00:00-05:00")
        local = value.astimezone(ROOM_TZ)
        if not 6 <= local.hour < 21:
            raise InputError("Model supports 06:00 <= America/New_York time < 21:00; outside-hours occupancy is unknown")
        return local

    @staticmethod
    def _valid_adc(value):
        arr = np.asarray(value)
        if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 4095)):
            raise InputError("Light values must be finite numeric ADC codes from 0 to 4095")
        return arr.astype(float)

    def _light(self, light, x, y):
        if not isinstance(light, dict) or light.get("unit", "adc") != "adc":
            raise InputError("light must use unit='adc'; lux is not calibrated")
        kind = light.get("kind")
        if kind == "sensors":
            if set(light) - {"kind", "unit", "K01", "K02", "K04"}:
                raise InputError("Unknown sensor light fields")
            try:
                values = [self._valid_adc(light[key]) for key in ("K01", "K02", "K04")]
            except KeyError as exc:
                raise InputError("All three ADC readings K01, K02 and K04 are required") from exc
            if any(v.ndim != 0 for v in values):
                raise InputError("Sensor readings must be scalar ADC values")
            k01, k02, k04 = map(float, values)
            return sensor_light_field(x, k01, k02, k04), k02 < 1500
        if kind == "grid":
            if set(light) - {"kind", "unit", "values"} or "values" not in light:
                raise InputError("Grid light requires only kind, unit and values")
            try:
                arr = self._valid_adc(light["values"])
            except (ValueError, TypeError) as exc:
                raise InputError("Grid light must be a 3 by 11 numeric matrix, indexed [y][x]") from exc
            if arr.shape != (3, 11):
                raise InputError("Grid light must have 3 rows (y) and 11 columns (x)")
            interp = RegularGridInterpolator((np.arange(.5, 3), np.arange(.5, 11)), arr)
            points = np.column_stack([np.clip(y.ravel(), .5, 2.5), np.clip(x.ravel(), .5, 10.5)])
            # Direct grid measurements are used unchanged at cell centers. Edges extend nearest center values.
            return interp(points).reshape(x.shape), False
        raise InputError("light.kind must be 'sensors' or 'grid'")

    def predict(self, light, timestamp=None, grid="cells"):
        local = self._timestamp(timestamp)
        if grid == "cells":
            x, y = np.arange(.5, 11), np.arange(.5, 3)
            area = np.ones((3, 11))
        elif grid == "dense":
            x, y = np.linspace(0, 11, 111), np.linspace(0, 3, 31)
            wx, wy = np.ones(111)*.1, np.ones(31)*.1
            wx[[0, -1]] *= .5; wy[[0, -1]] *= .5
            area = np.outer(wy, wx)
        else:
            raise InputError("grid must be 'cells' or 'dense'")
        xx, yy = np.meshgrid(x, y)
        light_field, floor_applied = self._light(light, xx, yy)
        hour = local.hour + .5  # Training observations were hourly means evaluated at bin centers.
        weekend = float(local.weekday() >= 5)
        pir, fit_variance = self.predict_points(light_field, hour, xx, yy, weekend)
        pir = pir.reshape(xx.shape); fit_variance = fit_variance.reshape(xx.shape)
        doorway = xx <= 3
        pir[doorway] = self.door_amplitudes[local.hour-6]*doorway_shape(xx, yy)[doorway]
        fit_variance[doorway] = 0
        noise = self.base_variance(np.column_stack([yy.ravel(), xx.ravel()])).reshape(xx.shape)
        variance = noise+fit_variance
        sd = np.sqrt(variance)
        mass = pir*area; total = float(mass.sum())
        share = mass/total if total > 0 else np.zeros_like(pir)
        normalized = pir/float(pir.max()) if pir.max() > 0 else np.zeros_like(pir)
        # The same ten chair cell centers define the summary in either output resolution.
        cx, cy = np.meshgrid(np.arange(4.5, 9), [.5, 2.5])
        clight, _ = self._light(light, cx, cy)
        chair, _ = self.predict_points(clight, hour, cx, cy, weekend)
        jain = float(chair.sum()**2/(len(chair)*np.sum(chair**2))) if chair.sum() > 0 else None
        return {
            "model_version": self.metadata["model_version"],
            "local_timestamp": local.isoformat(), "timezone": str(ROOM_TZ),
            "effective_local_hour": hour, "time_resolution": "hourly", "weekend": bool(weekend),
            "grid": {"kind": grid, "x": x.tolist(), "y": y.tolist(), "shape": list(xx.shape),
                     "axis_order": ["y", "x"], "x_edges": list(range(12)), "y_edges": list(range(4))},
            "light_adc": light_field.tolist(), "pir_index": pir.tolist(),
            "activity_share": share.tolist(), "relative_intensity": normalized.tolist(),
            "uncertainty": {"index": self.metadata["uncertainty_index"], "variance": variance.tolist(),
                            "sd": sd.tolist(), "lower_1sd": np.maximum(pir-sd, 0).tolist(),
                            "upper_1sd": (pir+sd).tolist(), "display_offset": 0,
                            "kind": "heuristic_1_model_sd_not_calibrated_interval"},
            "summary": {"mean_pir_index": float(total/area.sum()), "chair_uniformity": jain,
                        "activity_share_defined": total > 0},
            "input_processing": {"light_kind": light["kind"], "corridor_floor_applied": floor_applied,
                                 "doorway": "historical_hourly_prior_fixed_across_light_inputs"},
            "interpretation": {
                "pir_index": "Predicted PIR activity index on an hourly scale, not person count",
                "activity_share": "Area-weighted share of predicted activity; not occupancy probability",
                "relative_intensity": "PIR divided by this map's maximum, for display only",
                "live_light": "Use hourly-averaged ADC when available; instant readings are an approximation",
            },
        }
