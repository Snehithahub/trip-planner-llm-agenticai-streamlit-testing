import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from models import Itinerary

# Load environment variables from .env
load_dotenv()

# Initialize Gemini
model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")

async def generate_itinerary(city, date, interests, start_time, budget, pois):
    poi_list = "\n".join([f"{p['name']} ({p['lat']},{p['lng']})" for p in pois[:5]])
    prompt = f"""
    Generate a one-day itinerary in {city} on {date}, starting at {start_time}.
    Interests: {interests}, Budget: {budget}.
    Candidate POIs:
    {poi_list}
    
    Return ONLY JSON matching schema:
    {{
      "date": "...",
      "city": "...",
      "itinerary": [
        {{
          "id": "poi_1",
          "name": "string",
          "start_time": "HH:MM",
          "end_time": "HH:MM",
          "lat": float,
          "lng": float,
          "notes": "string",
          "estimated_cost": float
        }}
      ],
      "total_time_minutes": int,
      "total_cost": float
    }}
    """

    try:
        # Call Gemini via LangChain
        response = await model.ainvoke(prompt)   # async call
        content = response.content if hasattr(response, "content") else str(response)
        
        return Itinerary.parse_raw(content)
    except Exception:
        # fallback static itinerary
        return Itinerary(
            date=date,
            city=city,
            itinerary=[
                {"id": "poi1", "name": "Charminar", "start_time": "10:00", "end_time": "11:00",
                 "lat": 17.3616, "lng": 78.4747, "notes": "Historic site", "estimated_cost": 50},
                {"id": "poi2", "name": "Golconda Fort", "start_time": "11:30", "end_time": "13:00",
                 "lat": 17.3833, "lng": 78.4011, "notes": "Fort with great views", "estimated_cost": 100},
            ],
            total_time_minutes=300,
            total_cost=150
        )
