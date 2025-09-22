import os
import asyncio
import googlemaps
from typing import List, Dict

# googlemaps client; if GOOGLE_MAPS_KEY is empty we'll fall back
gmaps = googlemaps.Client(key=os.getenv("GOOGLE_MAPS_KEY", ""))

async def fetch_pois(city: str, interests: str) -> List[Dict]:
    """
    Return a short list of candidate POIs for the city/interests.
    If GOOGLE_MAPS_KEY is not set, returns a static demo list.
    """
    if not gmaps.key:
        return [
            {"id": "poi1", "name": "Charminar", "lat": 17.3616, "lng": 78.4747, "notes": "Historic monument", "estimated_cost": 50},
            {"id": "poi2", "name": "Golconda Fort", "lat": 17.3833, "lng": 78.4011, "notes": "Fort with great views", "estimated_cost": 100},
            {"id": "poi3", "name": "Paradise Biryani", "lat": 17.4350, "lng": 78.4483, "notes": "Famous biryani spot", "estimated_cost": 300},
        ]

    query = f"{interests} in {city}"
    loop = asyncio.get_event_loop()

    # googlemaps client is sync; offload so FastAPI isn't blocked
    def _places_call():
        return gmaps.places(query=query, radius=5000)

    results = await loop.run_in_executor(None, _places_call)
    pois: List[Dict] = []

    for r in results.get("results", [])[:8]:
        loc = r.get("geometry", {}).get("location", {})
        pois.append({
            "id": r.get("place_id", ""),
            "name": r.get("name", "unknown"),
            "lat": loc.get("lat"),   # may be None
            "lng": loc.get("lng"),   # may be None
            "notes": r.get("vicinity", ""),
            "estimated_cost": 0.0
        })

    return pois
