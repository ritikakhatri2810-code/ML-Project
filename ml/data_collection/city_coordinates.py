"""Geographic coordinates for 100 Indian cities in RainCast AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class CityCoordinate:
    """Canonical city name and WGS84 coordinates."""

    name: str
    latitude: float
    longitude: float


CITY_COORDINATES: dict[str, CityCoordinate] = {
    # Original 15 core cities
    "Delhi": CityCoordinate(name="Delhi", latitude=28.6139, longitude=77.2090),
    "Mumbai": CityCoordinate(name="Mumbai", latitude=19.0760, longitude=72.8777),
    "Kolkata": CityCoordinate(name="Kolkata", latitude=22.5726, longitude=88.3639),
    "Chennai": CityCoordinate(name="Chennai", latitude=13.0827, longitude=80.2707),
    "Bengaluru": CityCoordinate(name="Bengaluru", latitude=12.9716, longitude=77.5946),
    "Hyderabad": CityCoordinate(name="Hyderabad", latitude=17.3850, longitude=78.4867),
    "Lucknow": CityCoordinate(name="Lucknow", latitude=26.8467, longitude=80.9462),
    "Patna": CityCoordinate(name="Patna", latitude=25.5941, longitude=85.1376),
    "Jaipur": CityCoordinate(name="Jaipur", latitude=26.9124, longitude=75.7873),
    "Pune": CityCoordinate(name="Pune", latitude=18.5204, longitude=73.8567),
    "Bhopal": CityCoordinate(name="Bhopal", latitude=23.2599, longitude=77.4126),
    "Guwahati": CityCoordinate(name="Guwahati", latitude=26.1445, longitude=91.7362),
    "Dehradun": CityCoordinate(name="Dehradun", latitude=30.3165, longitude=78.0322),
    "Ahmedabad": CityCoordinate(name="Ahmedabad", latitude=23.0225, longitude=72.5714),
    "Bhubaneswar": CityCoordinate(name="Bhubaneswar", latitude=20.2961, longitude=85.8245),
    # Additional 85 major Indian cities across all regions
    "Surat": CityCoordinate(name="Surat", latitude=21.1702, longitude=72.8311),
    "Vadodara": CityCoordinate(name="Vadodara", latitude=22.3072, longitude=73.1812),
    "Rajkot": CityCoordinate(name="Rajkot", latitude=22.3039, longitude=70.8022),
    "Bhavnagar": CityCoordinate(name="Bhavnagar", latitude=21.7645, longitude=72.1519),
    "Jamnagar": CityCoordinate(name="Jamnagar", latitude=22.4707, longitude=70.0577),
    "Nagpur": CityCoordinate(name="Nagpur", latitude=21.1458, longitude=79.0882),
    "Nashik": CityCoordinate(name="Nashik", latitude=19.9975, longitude=73.7898),
    "Aurangabad": CityCoordinate(name="Aurangabad", latitude=19.8762, longitude=75.3433),
    "Solapur": CityCoordinate(name="Solapur", latitude=17.6599, longitude=75.9064),
    "Kolhapur": CityCoordinate(name="Kolhapur", latitude=16.7050, longitude=74.2433),
    "Amravati": CityCoordinate(name="Amravati", latitude=20.9374, longitude=77.7796),
    "Thane": CityCoordinate(name="Thane", latitude=19.2183, longitude=72.9781),
    "Kanpur": CityCoordinate(name="Kanpur", latitude=26.4499, longitude=80.3319),
    "Varanasi": CityCoordinate(name="Varanasi", latitude=25.3176, longitude=82.9739),
    "Agra": CityCoordinate(name="Agra", latitude=27.1767, longitude=78.0081),
    "Prayagraj": CityCoordinate(name="Prayagraj", latitude=25.4358, longitude=81.8463),
    "Meerut": CityCoordinate(name="Meerut", latitude=28.9845, longitude=77.7064),
    "Ghaziabad": CityCoordinate(name="Ghaziabad", latitude=28.6692, longitude=77.4538),
    "Noida": CityCoordinate(name="Noida", latitude=28.5355, longitude=77.3910),
    "Bareilly": CityCoordinate(name="Bareilly", latitude=28.3670, longitude=79.4304),
    "Gorakhpur": CityCoordinate(name="Gorakhpur", latitude=26.7606, longitude=83.3732),
    "Moradabad": CityCoordinate(name="Moradabad", latitude=28.8386, longitude=78.7733),
    "Aligarh": CityCoordinate(name="Aligarh", latitude=27.8974, longitude=78.0880),
    "Jhansi": CityCoordinate(name="Jhansi", latitude=25.4484, longitude=78.5685),
    "Indore": CityCoordinate(name="Indore", latitude=22.7196, longitude=75.8577),
    "Jabalpur": CityCoordinate(name="Jabalpur", latitude=23.1815, longitude=79.9864),
    "Gwalior": CityCoordinate(name="Gwalior", latitude=26.2183, longitude=78.1828),
    "Ujjain": CityCoordinate(name="Ujjain", latitude=23.1765, longitude=75.7885),
    "Raipur": CityCoordinate(name="Raipur", latitude=21.2514, longitude=81.6296),
    "Bilaspur": CityCoordinate(name="Bilaspur", latitude=22.0797, longitude=82.1409),
    "Ranchi": CityCoordinate(name="Ranchi", latitude=23.3441, longitude=85.3096),
    "Jamshedpur": CityCoordinate(name="Jamshedpur", latitude=22.8046, longitude=86.2029),
    "Dhanbad": CityCoordinate(name="Dhanbad", latitude=23.7957, longitude=86.4304),
    "Gaya": CityCoordinate(name="Gaya", latitude=24.7914, longitude=85.0002),
    "Muzaffarpur": CityCoordinate(name="Muzaffarpur", latitude=26.1209, longitude=85.3647),
    "Bhagalpur": CityCoordinate(name="Bhagalpur", latitude=25.2425, longitude=86.9842),
    "Cuttack": CityCoordinate(name="Cuttack", latitude=20.4625, longitude=85.8830),
    "Rourkela": CityCoordinate(name="Rourkela", latitude=22.2604, longitude=84.8536),
    "Siliguri": CityCoordinate(name="Siliguri", latitude=26.7271, longitude=88.3953),
    "Durgapur": CityCoordinate(name="Durgapur", latitude=23.5204, longitude=87.3119),
    "Asansol": CityCoordinate(name="Asansol", latitude=23.6739, longitude=86.9524),
    "Howrah": CityCoordinate(name="Howrah", latitude=22.5958, longitude=88.2636),
    "Jodhpur": CityCoordinate(name="Jodhpur", latitude=26.2389, longitude=73.0243),
    "Udaipur": CityCoordinate(name="Udaipur", latitude=24.5854, longitude=73.7125),
    "Kota": CityCoordinate(name="Kota", latitude=25.2138, longitude=75.8648),
    "Bikaner": CityCoordinate(name="Bikaner", latitude=28.0229, longitude=73.3119),
    "Ajmer": CityCoordinate(name="Ajmer", latitude=26.4499, longitude=74.6399),
    "Chandigarh": CityCoordinate(name="Chandigarh", latitude=30.7333, longitude=76.7794),
    "Ludhiana": CityCoordinate(name="Ludhiana", latitude=30.9010, longitude=75.8573),
    "Amritsar": CityCoordinate(name="Amritsar", latitude=31.6340, longitude=74.8723),
    "Jalandhar": CityCoordinate(name="Jalandhar", latitude=31.3260, longitude=75.5762),
    "Patiala": CityCoordinate(name="Patiala", latitude=30.3398, longitude=76.3869),
    "Faridabad": CityCoordinate(name="Faridabad", latitude=28.4089, longitude=77.3178),
    "Gurugram": CityCoordinate(name="Gurugram", latitude=28.4595, longitude=77.0266),
    "Hisar": CityCoordinate(name="Hisar", latitude=29.1492, longitude=75.7217),
    "Shimla": CityCoordinate(name="Shimla", latitude=31.1048, longitude=77.1734),
    "Srinagar": CityCoordinate(name="Srinagar", latitude=34.0837, longitude=74.7973),
    "Jammu": CityCoordinate(name="Jammu", latitude=32.7266, longitude=74.8570),
    "Leh": CityCoordinate(name="Leh", latitude=34.1526, longitude=77.5771),
    "Visakhapatnam": CityCoordinate(name="Visakhapatnam", latitude=17.6868, longitude=83.2185),
    "Vijayawada": CityCoordinate(name="Vijayawada", latitude=16.5062, longitude=80.6480),
    "Guntur": CityCoordinate(name="Guntur", latitude=16.3067, longitude=80.4365),
    "Tirupati": CityCoordinate(name="Tirupati", latitude=13.6288, longitude=79.4192),
    "Warangal": CityCoordinate(name="Warangal", latitude=17.9689, longitude=79.5941),
    "Mysuru": CityCoordinate(name="Mysuru", latitude=12.2958, longitude=76.6394),
    "Mangaluru": CityCoordinate(name="Mangaluru", latitude=12.9141, longitude=74.8560),
    "Hubballi": CityCoordinate(name="Hubballi", latitude=15.3647, longitude=75.1240),
    "Belagavi": CityCoordinate(name="Belagavi", latitude=15.8497, longitude=74.4977),
    "Coimbatore": CityCoordinate(name="Coimbatore", latitude=11.0168, longitude=76.9558),
    "Madurai": CityCoordinate(name="Madurai", latitude=9.9252, longitude=78.1198),
    "Tiruchirappalli": CityCoordinate(name="Tiruchirappalli", latitude=10.7905, longitude=78.7047),
    "Salem": CityCoordinate(name="Salem", latitude=11.6643, longitude=78.1460),
    "Tirunelveli": CityCoordinate(name="Tirunelveli", latitude=8.7139, longitude=77.7567),
    "Kochi": CityCoordinate(name="Kochi", latitude=9.9312, longitude=76.2673),
    "Thiruvananthapuram": CityCoordinate(name="Thiruvananthapuram", latitude=8.5241, longitude=76.9366),
    "Kozhikode": CityCoordinate(name="Kozhikode", latitude=11.2588, longitude=75.7804),
    "Thrissur": CityCoordinate(name="Thrissur", latitude=10.5276, longitude=76.2144),
    "Panaji": CityCoordinate(name="Panaji", latitude=15.4909, longitude=73.8278),
    "Puducherry": CityCoordinate(name="Puducherry", latitude=11.9416, longitude=79.8083),
    "Shillong": CityCoordinate(name="Shillong", latitude=25.5788, longitude=91.8933),
    "Imphal": CityCoordinate(name="Imphal", latitude=24.8170, longitude=93.9368),
    "Agartala": CityCoordinate(name="Agartala", latitude=23.8315, longitude=91.2868),
    "Aizawl": CityCoordinate(name="Aizawl", latitude=23.7271, longitude=92.7176),
    "Kohima": CityCoordinate(name="Kohima", latitude=25.6751, longitude=94.1086),
    "Gangtok": CityCoordinate(name="Gangtok", latitude=27.3389, longitude=88.6065),
}

SUPPORTED_CITIES: tuple[str, ...] = tuple(CITY_COORDINATES.keys())

_CITY_LOOKUP: dict[str, CityCoordinate] = {
    city.lower(): coord for city, coord in CITY_COORDINATES.items()
}


def get_city_coordinates(city_name: str) -> CityCoordinate:
    """Return canonical CityCoordinate for a city name (case-insensitive)."""
    cleaned = city_name.strip()
    if not cleaned:
        raise ValueError("City name cannot be empty.")

    match = _CITY_LOOKUP.get(cleaned.lower())
    if match is None:
        supported = ", ".join(SUPPORTED_CITIES)
        raise ValueError(
            f"Unsupported city '{city_name}'. Supported cities: {supported}"
        )
    return match


def resolve_city_names(cities: Iterable[str]) -> list[CityCoordinate]:
    """Resolve and deduplicate city names while preserving order."""
    resolved: list[CityCoordinate] = []
    seen: set[str] = set()
    for city in cities:
        coord = get_city_coordinates(city)
        if coord.name not in seen:
            seen.add(coord.name)
            resolved.append(coord)
    if not resolved:
        raise ValueError("At least one city must be specified.")
    return resolved
