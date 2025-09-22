import getpass
import os
import re
import json
from datetime import datetime, timedelta
import requests
from langchain.chat_models import init_chat_model
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate
from serpapi import GoogleSearch

# --------------------------
# 1️⃣ Initialize Google Gemini
# --------------------------
if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter Google Gemini API key: ")

model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")

# --------------------------
# 2️⃣ Extract Structured Trip Details
# --------------------------
def find_trip_details(user_input, model):
    prompt_template = PromptTemplate(
        input_variables=["user_input"],
        template="""
        Extract the following details from the user input:
        - destination
        - start_date
        - start_time
        - total_time (days, hours, minutes)
        - number_of_people
        - estimated_cost

        Respond strictly in JSON format. Use null for missing details.
        User input: "{user_input}"
        """
    )
    final_prompt = prompt_template.format(user_input=user_input)
    response = model.invoke(final_prompt)
    raw_response = response.content
    cleaned = re.sub(r"^```(json)?|```$", "", raw_response.strip(), flags=re.MULTILINE).strip()
    try:
        details = json.loads(cleaned)
    except Exception as e:
        print("Error parsing JSON:", e)
        details = {"error": "Invalid JSON from model", "raw": raw_response}
    return details

# --------------------------
# 3️⃣ Fill missing times
# --------------------------
def fill_trip_times(details):
    now = datetime.now()

    # Start date
    if details.get("start_date"):
        try:
            start_date = datetime.strptime(details["start_date"], "%d-%m-%Y")
        except:
            start_date = now
    else:
        start_date = now

    # Start time
    if details.get("start_time"):
        try:
            t = datetime.strptime(details["start_time"], "%I:%M %p")
            start_datetime = datetime.combine(start_date.date(), t.time())
        except:
            start_datetime = datetime.combine(start_date.date(), now.time())
    else:
        start_datetime = datetime.combine(start_date.date(), now.time())

    details["start_time"] = start_datetime.strftime("%I:%M %p, %d-%m-%Y")

    # End time
    days = 1
    if details.get("total_time"):
        m = re.search(r"(\d+)", str(details["total_time"]))
        if m:
            days = int(m.group(1))
    end_datetime = start_datetime + timedelta(days=days)
    details["end_time"] = end_datetime.replace(hour=23, minute=59).strftime("%I:%M %p, %d-%m-%Y")

    return details

# --------------------------
# 4️⃣ WebSearch Tool using SerpAPI
# --------------------------
SERPAPI_KEY = "e18fb914caef7c7f2ea422d8ba76bea0f4d7a9f688c0f08601fdd22021d6227d"

def web_search(query: str) -> str:
    params = {
        "engine": "google",
        "q": query,
        "api_key": SERPAPI_KEY,
        "num": "10"
    }
    search = GoogleSearch(params)
    results = search.get_dict()
    info = []
    for r in results.get("organic_results", []):
        info.append(f"{r.get('title')}: {r.get('link')}")
    return "\n".join(info)

# --------------------------
# 5️⃣ Weather Tool using OpenWeather
# --------------------------
OPENWEATHER_KEY = "a7a970d978eb64fed9934bb64921389f"

def get_restaurants(city, num=5):
    query = f"top restaurants in {city}"
    search = GoogleSearch({
        "q": query,
        "location": city,
        "hl": "en",
        "gl": "in",
        "api_key": SERPAPI_KEY
    })
    results = search.get_dict()
    
    # Safely get local_results
    local_results = results.get("local_results")
    if not local_results or not isinstance(local_results, list):
        print(f"⚠️ No local results found for {city}")
        return []

    restaurants = []
    for r in local_results[:num]:
        restaurants.append({
            "name": r.get("title"),
            "address": r.get("address"),
            "rating": r.get("rating"),
            "link": r.get("link")
        })
    return restaurants


def get_weather(input_text: str) -> str:
    # Expect input_text like: "city: Tirupati, date: 20-09-2025"
    try:
        m_city = re.search(r"city:\s*([^,]+)", input_text)
        m_date = re.search(r"date:\s*(\d{2}-\d{2}-\d{4})", input_text)
        city = m_city.group(1).strip() if m_city else None
        date = m_date.group(1).strip() if m_date else None
        if not city or not date:
            return "Error: city or date missing"

        url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={OPENWEATHER_KEY}&units=metric"
        resp = requests.get(url).json()
        for item in resp.get("list", []):
            dt_txt = item["dt_txt"].split()[0]
            if dt_txt == datetime.strptime(date, "%d-%m-%Y").strftime("%Y-%m-%d"):
                weather = item["weather"][0]["description"]
                temp = item["main"]["temp"]
                return f"{weather}, {temp}°C"
        return "Weather data not available"
    except Exception as e:
        return f"Error fetching weather: {e}"

# --------------------------
# 6️⃣ Wrap tools as LangChain Tools
# --------------------------
search_tool = Tool(
    name="WebSearch",
    func=web_search,
    description="Search for attractions, restaurants, temples, activities, and food in a city"
)

weather_tool = Tool(
    name="Weather",
    func=get_weather,
    description="Get weather for a city on a specific date. Provide input like 'city: Tirupati, date: 20-09-2025'."
)
restaurant_tool = Tool(
    name="Restaurants",
    func=get_restaurants,
    description="Get top restaurants in a city"
)

# --------------------------
# 7️⃣ Initialize Agent
# --------------------------
agent = initialize_agent(
    tools=[search_tool, weather_tool,restaurant_tool],
    llm=model,
    agent="zero-shot-react-description",
    handle_parsing_errors=True,
    verbose=True
)

# --------------------------
# 8️⃣ User input and details
# --------------------------
user_input = input("Enter your trip request (e.g., 3-day trip to Tirupati for 2 people):\n> ")
details = find_trip_details(user_input, model)
details = fill_trip_times(details)

# Fill missing fields interactively
for field in ["destination", "number_of_people", "estimated_cost"]:
    if not details.get(field):
        value = input(f"⚠️ Please provide your {field}: ")
        details[field] = value

# --------------------------
# 9️⃣ Agent prompt
# --------------------------
agent_prompt = f"""
Plan a detailed trip itinerary based on the following trip details:

Destination: {details['destination']}
Start Time: {details['start_time']}
End Time: {details['end_time']}
Number of People: {details['number_of_people']}
Estimated Cost: {details.get('estimated_cost', 'Not provided')}

For each day, fetch:
- attractions, temples, activities using WebSearch tool
- top restaurants using Restaurants tool
- weather using Weather tool

Output a structured JSON itinerary day by day with:
- activities
- restaurants
- weather
- optional travel info (bus/plane/cab)
"""

# --------------------------
# 10️⃣ Run Agent
# --------------------------
response = agent.run(agent_prompt)
print("\nGenerated Trip Itinerary:\n")
print(response)
"""```json
{
  "tripItinerary": {
    "destination": "Tirupati",
    "startDate": "21-09-2025",
    "endDate": "23-09-2025",
    "numPeople": 4,
    "estimatedCost": 5000,
    "days": [
      {
        "date": "21-09-2025",
        "weather": "broken clouds, 29.91°C",
        "activities": [
          "Visit Tirumala Venkateswara Temple",
          "Explore other temples mentioned in WebSearch results (e.g., from TravelTriangle, Holidify, etc.)",
          "Engage in other activities mentioned in WebSearch results (e.g., from Agoda, Travel and Leisure Asia, etc.)"
        ],
        "restaurants": [
          "Select restaurants from TripAdvisor, Zomato, Makemytrip, or EazyDiner based on preferences (vegetarian, etc.)"
        ],
        "travelInfo": "Travel arrangements to Tirupati (bus, train, or plane) to be planned separately."
      },
      {
        "date": "22-09-2025",
        "weather": "overcast clouds, 23.48°C",
        "activities": [
          "Continue exploring temples and attractions started on Day 1.",
          "Consider visiting additional attractions based on WebSearch results."
        ],
        "restaurants": [
          "Choose restaurants from online resources mentioned above based on preferences and location."
        ],
        "travelInfo": "Local transport within Tirupati (auto-rickshaws, taxis) can be used as needed."
      },
      {
        "date": "23-09-2025",
        "weather": "To be fetched using Weather tool (input: city: Tirupati, date: 23-09-2025)",
        "activities": [
          "Departure from Tirupati"
        ],
        "restaurants": [],
        "travelInfo": "Travel arrangements for departure from Tirupati."
      }
    ]
  }
}
```"""