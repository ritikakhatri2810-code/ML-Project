"""Data collection subpackage for RainCast AI."""

from ml.data_collection.city_coordinates import (
    CITY_COORDINATES,
    SUPPORTED_CITIES,
    CityCoordinate,
    get_city_coordinates,
    resolve_city_names,
)

__all__ = [
    "CITY_COORDINATES",
    "SUPPORTED_CITIES",
    "CityCoordinate",
    "get_city_coordinates",
    "resolve_city_names",
]
