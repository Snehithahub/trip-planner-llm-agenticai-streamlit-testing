import streamlit as st
import os
import re
import json
from datetime import datetime, timedelta
import requests
from langchain.chat_models import init_chat_model
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate
from serpapi import GoogleSearch

# --- API KEYS ---
if not os.environ.get("GOOGLE_API_KEY"):
    st.warning("Set GOOGLE_API_KEY in your environment before running.")
SERPAPI_KEY = "e18fb914caef7c7f2ea422d8ba76bea0f4d7a9f688c0f08601fdd22021d6227d"
OPENWEATHER_KEY = "a7a970d978eb64fed9934bb64921389f"

# --- LangChain Model ---
@st.cache_resource
def get_model():
    return init_chat_model("gemini-1.5-flash", model_provider="google_genai")
model = get_model()

# --- Helper Functions (from your script) ---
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
        details = {"error": "Invalid JSON from model", "raw": raw_response}
    return details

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
    local_results = results.get("local_results")
    if not local_results or not isinstance(local_results, list):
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

# --- LangChain Tools & Agent ---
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
@st.cache_resource
def get_agent():
    return initialize_agent(
        tools=[search_tool, weather_tool, restaurant_tool],
        llm=model,
        agent="zero-shot-react-description",
        handle_parsing_errors=True,
        verbose=False
    )
agent = get_agent()

# --- Streamlit UI ---
st.set_page_config(page_title="Trip Planner Chatbot", page_icon="🗺️")
st.title("🗺️ Trip Planner Chatbot")
st.write("Describe your trip (e.g., '3-day trip to Tirupati for 2 people').")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Your message:", key="user_input")
if st.button("Send") and user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.spinner("Planning your trip..."):
        details = find_trip_details(user_input, model)
        details = fill_trip_times(details)
        # Fill missing fields with dummy values for demo
        for field in ["destination", "number_of_people", "estimated_cost"]:
            if not details.get(field):
                details[field] = "Not specified"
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
        it should be in points format.
        """
        response = agent.run(agent_prompt)
        st.session_state.chat_history.append({"role": "assistant", "content": response})

# Display chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Bot:**\n```\n{msg['content']}\n```")

st.caption("Built for Hackathon 🚀")

"""```json
{
  "itinerary": {
    "day1": {
      "date": "21-09-2025",
      "weather": "broken clouds, 30.57°C",
      "arrivalTime": "01:20 PM",
      "activities": [
        "Check into hotel",
        "Visit Tirumala Venkateswara Temple (if time permits)",
        "Explore local markets"
      ],
      "restaurants": [
        "Find restaurants using links from WebSearch results (e.g., Tripadvisor, Zomato)"
      ],
      "travel": "Information not provided, plan accordingly based on arrival method"
    },
    "day2": {
      "date": "22-09-2025",
      "weather": "overcast clouds, 23.48°C",
      "activities": [
        "Visit other temples listed in WebSearch results",
        "Explore other attractions mentioned in WebSearch results (e.g., waterfalls, parks)",
        "Consider any unique activities listed in WebSearch results"

      ],
      "restaurants": [
        "Find restaurants using links from WebSearch results (e.g., Tripadvisor, Zomato)"
      ],
      "travel": "Local transport (auto, taxi, bus) within Tirupati"
    },
    "day3": {
      "date": "23-09-2025",
      "weather": "overcast clouds, 22.46°C",
      "departureTime": "11:59 PM",
      "activities": [
        "Visit any remaining attractions or temples",
        "Souvenir shopping",
        "Depart from Tirupati"
      ],
      "restaurants": [
        "Find restaurants using links from WebSearch results (e.g., Tripadvisor, Zomato)"
      ],
      "travel": "Information not provided, plan accordingly based on departure method"
    }
  }
}"""