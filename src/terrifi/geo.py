"""The sphere TerriFi lives on.

Latitude and longitude are spherical coordinates on a sphere of the Earth's mean radius, so
areas and distances are on that sphere (they differ from the WGS84 ellipsoid's by about 0.1%).
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088  # mean radius

# (latitude range, longitude range) boxes covering the US (a fit reports held-out R^2 there too)
US_REGIONS = {
    "contiguous": ((24.3, 49.5), (-125.0, -66.8)),
    "alaska": ((51.0, 71.5), (-180.0, -129.9)),
    "aleutians_west": ((51.0, 55.0), (172.0, 180.0)),
    "hawaii": ((18.8, 22.4), (-160.6, -154.6)),
    "puerto_rico": ((17.8, 18.6), (-68.0, -65.2)),
    "virgin_islands": ((17.6, 18.5), (-65.2, -64.5)),
    "guam_northern_marianas": ((13.2, 20.6), (144.6, 146.1)),
    "american_samoa": ((-14.6, -11.0), (-171.2, -168.1)),
}


def to_unit(latlon: np.ndarray) -> np.ndarray:
    """(n, 2) latitude, longitude in degrees to (n, 3) unit vectors."""
    lat, lon = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def to_latlon(unit: np.ndarray) -> np.ndarray:
    """(n, 3) unit vectors to (n, 2) latitude, longitude in degrees."""
    lat = np.degrees(np.arcsin(np.clip(unit[:, 2], -1, 1)))
    return np.column_stack([lat, np.degrees(np.arctan2(unit[:, 1], unit[:, 0]))])


def in_us(latlon: np.ndarray) -> np.ndarray:
    """(n,) whether each (latitude, longitude) lies in one of the `US_REGIONS` boxes."""
    lat, lon = latlon[:, 0], latlon[:, 1]
    inside = np.zeros(len(latlon), dtype=bool)
    for (south, north), (west, east) in US_REGIONS.values():
        inside |= (lat > south) & (lat < north) & (lon > west) & (lon < east)
    return inside
