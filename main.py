from fastapi import FastAPI
from models import ConversationResponse
from services.llm import generate_itinerary
from services.pois import fetch_pois

app = FastAPI(title="AI Trip Planner")

# Fields we need from the user
REQUIRED_FIELDS = ["city", "date", "interests", "start_time", "budget"]

@app.get("/")
def healthcheck():
    return {"status": "ok"}

@app.post("/conversational-itinerary", response_model=ConversationResponse)
async def conversational_itinerary(payload: dict):
    # Step 1: Check for missing fields
    missing = [f for f in REQUIRED_FIELDS if f not in payload or not payload[f]]
    if missing:
        ask_map = {
            "city": "Which city are you planning to visit?",
            "date": "When is your trip?",
            "interests": "What are your main interests? (e.g. food, history, nightlife)",
            "start_time": "What time do you want to start your day?",
            "budget": "What’s your budget per person (approx)?"
        }
        return ConversationResponse(status="incomplete", ask=ask_map[missing[0]])

    # Step 2: If all info is present → fetch POIs
    pois = await fetch_pois(payload["city"], payload["interests"])

    # Step 3: Generate itinerary using LLM (Gemini)
    itinerary = await generate_itinerary(
        payload["city"], payload["date"], payload["interests"],
        payload["start_time"], payload["budget"], pois
    )

    return ConversationResponse(status="ready", itinerary=itinerary)
