from pydantic import BaseModel
from typing import List, Optional

class POI(BaseModel):
    id: str
    name: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    lat: Optional[float] = None   # now optional
    lng: Optional[float] = None   # now optional
    notes: Optional[str] = None
    estimated_cost: Optional[float] = None

class Itinerary(BaseModel):
    date: str
    city: str
    itinerary: List[POI]
    total_time_minutes: int
    total_cost: float

class ConversationResponse(BaseModel):
    status: str   # "incomplete" | "ready"
    ask: Optional[str] = None
    itinerary: Optional[Itinerary] = None
