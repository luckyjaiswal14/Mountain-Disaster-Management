"""Terrain indicators.

Main route: Earth Engine at point locations (gee/10_static_point_features.py: Copernicus GLO-30, MERIT Hydro).
This module is the OFFLINE route for a DEM you hold as a numpy array (e.g. a GeoTIFF read with rasterio) and
for deriving TWI. Conventions: aspect = compass direction the slope FACES (downslope), degrees clockwise from north;
curvature = Zevenbergen-Thorne total curvature 2(D+E) in 1/m, positive = concave (valley/hollow), negative = convex (ridge).
"""
from __future__ import annotations

import numpy as np


def slope_aspect(z: np.ndarray, dx: float, dy: float | None = None):
    """Horn (1981) slope (degrees) and aspect (degrees from north, clockwise) on a north-up grid (row 0 = north)."""
    dy = dy or dx
    p = np.pad(z.astype(float), 1, mode="edge")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
    dzdy_north = -((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dy)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy_north)))
    aspect = np.degrees(np.arctan2(-dzdx, -dzdy_north)) % 360
    aspect = np.where(slope < 1e-9, np.nan, aspect)      # flat cells have no aspect
    return slope, aspect


def curvature(z: np.ndarray, dx: float, dy: float | None = None) -> np.ndarray:
    dy = dy or dx
    p = np.pad(z.astype(float), 1, mode="edge")
    D = ((p[1:-1, :-2] + p[1:-1, 2:]) / 2 - z) / dx ** 2
    E = ((p[:-2, 1:-1] + p[2:, 1:-1]) / 2 - z) / dy ** 2
    return 2 * (D + E)


def twi(flow_acc_cells: np.ndarray, slope_deg: np.ndarray, cell_m: float, min_slope_deg: float = 0.5) -> np.ndarray:
    """TWI = ln(a / tan(beta)); a = specific catchment area (m) = contributing cells * cell_m. Slope floored to avoid infinity."""
    a = np.maximum(flow_acc_cells, 1) * cell_m
    return np.log(a / np.tan(np.radians(np.maximum(slope_deg, min_slope_deg))))


def aspect_components(aspect_deg):
    """sin/cos encoding so 359 deg and 1 deg are close. Flat cells (NaN aspect) stay NaN."""
    r = np.radians(aspect_deg)
    return np.sin(r), np.cos(r)
