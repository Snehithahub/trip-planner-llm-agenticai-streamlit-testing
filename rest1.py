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

    if details.get("start_date"):
        try:
            start_date = datetime.strptime(details["start_date"], "%d-%m-%Y")
        except:
            start_date = now
    else:
        start_date = now

    if details.get("start_time"):
        try:
            t = datetime.strptime(details["start_time"], "%I:%M %p")
            start_datetime = datetime.combine(start_date.date(), t.time())
        except:
            start_datetime = datetime.combine(start_date.date(), now.time())
    else:
        start_datetime = datetime.combine(start_date.date(), now.time())

    details["start_time"] = start_datetime.strftime("%I:%M %p, %d-%m-%Y")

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
# 5️⃣ Restaurants Tool
# --------------------------
def get_restaurants(city, num=5):
    params = {
        "engine": "google",
        "q": f"top restaurants in {city}",
        "location": city,
        "hl": "en",
        "gl": "in",
        "api_key": SERPAPI_KEY
    }
    search = GoogleSearch(params)
    results = search.get_dict()
    
    restaurants = []
    local_results = results.get("local_results", [])
    if not isinstance(local_results, list):
        local_results = []  # fallback if key missing or wrong type

    for r in local_results[:num]:
        restaurants.append({
            "name": r.get("title"),
            "address": r.get("address"),
            "rating": r.get("rating"),
            "link": r.get("link")
        })
    return restaurants

# --------------------------
# 6️⃣ Weather Tool using OpenWeather
# --------------------------
OPENWEATHER_KEY = "a7a970d978eb64fed9934bb64921389f"

def get_weather(input_text: str) -> str:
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
# 7️⃣ Wrap Tools
# --------------------------
search_tool = Tool(
    name="WebSearch",
    func=web_search,
    description="Search for attractions, temples, and activities in a city."
)

restaurant_tool = Tool(
    name="Restaurants",
    func=get_restaurants,
    description="Get top restaurants in a city with name, address, rating, and link."
)

weather_tool = Tool(
    name="Weather",
    func=get_weather,
    description="Get weather for a city on a specific date. Format: 'city: <city>, date: <dd-mm-yyyy>'."
)

# --------------------------
# 8️⃣ Initialize Agent
# --------------------------
agent = initialize_agent(
    tools=[search_tool, restaurant_tool, weather_tool],
    llm=model,
    agent="zero-shot-react-description",  # use zero-shot to avoid chat_history error
    handle_parsing_errors=True,
    verbose=True
)
# --------------------------
# 9️⃣ User input & details
# --------------------------
user_input = "2days trip to tirupati,cost 5000,4people"
details = find_trip_details(user_input, model)
details = fill_trip_times(details)

for field in ["destination", "number_of_people", "estimated_cost"]:
    if not details.get(field):
        value = input(f"⚠️ Please provide your {field}: ")
        details[field] = value

# --------------------------
# 🔟 Agent Prompt
# --------------------------
agent_prompt = f"""
Plan a detailed trip itinerary for {details['destination']} from {details['start_time']} to {details['end_time']} for {details['number_of_people']} people.

For each day:
- Use the WebSearch tool to fetch attractions and activities.
- Use the Restaurants tool to fetch the top 5 restaurants (include name, address, rating, link).
- Use the Weather tool to fetch the daily weather.

Output the itinerary in JSON format with fields:
- date
- weather
- activities (list)
- restaurants (list of dicts)
- optional travel info
"""

# --------------------------
# 1️⃣1️⃣ Run Agent
# --------------------------
response = agent.run(agent_prompt)
print("\nGenerated Trip Itinerary:\n")
print(response)


"""
```json
{
  "itinerary": [
    {
      "date": "20-09-2025",
      "weather": "broken clouds, 30.57°C",
      "activities": [
        "Visit Tirumala Venkateswara Temple (assuming arrival allows)",
        "Explore local markets"
      ],
      "restaurants": [],
      "travel_info": "Arrive in Tirupati by 05:25 PM. Check into hotel. Consider local transport options like taxis or auto-rickshaws."
    },
    {
      "date": "21-09-2025",
      "weather": "overcast clouds, 25.07°C",
      "activities": [
        "Visit Sri Kapileswara Swamy Temple",
        "Explore the Seven Hills of Tirupati",
        "Visit other significant temples as per interest",
        "Enjoy a cultural performance (if available)"
      ],
      "restaurants": [],
      "travel_info": "Use local transport to move between locations."
    },
    {
      "date": "22-09-2025",
      "weather": "Information not available",
      "activities": [
        "Visit any remaining attractions",
        "Souvenir shopping",
        "Depart from Tirupati before 11:59 PM"

      ],
      "restaurants": [],
      "travel_info": "Arrange transportation to the airport/railway station in advance."
    }
  ]
}"""