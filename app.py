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

# --------------------------
# API KEYS
# --------------------------
SERPAPI_KEY = "your_serpapi_key_here"
OPENWEATHER_KEY = "your_openweather_key_here"

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = st.text_input("Enter Google Gemini API key:", type="password")

# --------------------------
# Initialize Google Gemini
# --------------------------
model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")

# --------------------------
# Extract Trip Details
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
    except Exception:
        details = {"error": "Invalid JSON from model", "raw": raw_response}
    return details

# --------------------------
# Fill Trip Times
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
# Tools
# --------------------------
def web_search(query: str) -> str:
    params = {"engine": "google", "q": query, "api_key": SERPAPI_KEY, "num": "10"}
    search = GoogleSearch(params)
    results = search.get_dict()
    info = []
    for r in results.get("organic_results", []):
        info.append(f"{r.get('title')}: {r.get('link')}")
    return "\n".join(info)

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
        local_results = []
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

search_tool = Tool(name="WebSearch", func=web_search, description="Search for attractions, temples, and activities in a city.")
restaurant_tool = Tool(name="Restaurants", func=get_restaurants, description="Get top restaurants in a city with name, address, rating, and link.")
weather_tool = Tool(name="Weather", func=get_weather, description="Get weather for a city on a specific date. Format: 'city: <city>, date: <dd-mm-yyyy>'.")

# --------------------------
# Initialize Agent
# --------------------------
agent = initialize_agent(
    tools=[search_tool, restaurant_tool, weather_tool],
    llm=model,
    agent="zero-shot-react-description",
    handle_parsing_errors=True,
    verbose=True
)

# --------------------------
# Streamlit UI
# --------------------------
st.title("🧳 AI Trip Planner")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
if prompt := st.chat_input("Where do you want to go? (e.g., 2 days trip to Tirupati, cost 5000, 4 people)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # Extract details
    details = find_trip_details(prompt, model)
    details = fill_trip_times(details)

    # Fill missing fields manually
    for field in ["destination", "number_of_people", "estimated_cost"]:
        if not details.get(field):
            details[field] = st.text_input(f"⚠️ Please provide your {field}:")

    # Build agent prompt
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

    # Run the agent
    raw_itinerary = agent.run(agent_prompt)

    # Post-process response into natural sentences
    def final_response(resp_text, model):
        prompt_template = PromptTemplate(
            input_variables=["resp_text"],
            template="""
            Convert the following JSON trip plan into a human-readable trip timeline:

            {resp_text}
            """
        )
        final_prompt = prompt_template.format(resp_text=resp_text)
        response = model.invoke(final_prompt)
        return response.content if hasattr(response, "content") else str(response)

    human_friendly = final_response(raw_itinerary, model)

    # Save to chat history
    st.session_state.messages.append({"role": "assistant", "content": human_friendly})

    # Display response
    with st.chat_message("assistant"):
        st.write(human_friendly) 
    """Trip to Tirupati: September 21-23, 2025

September 21, 2025 (Weather: Data not available)

Morning/Afternoon: Visit Tirumala Venkateswara Temple, Explore Sri Govindarajaswamy Temple, Take a walk in the Tirupati Zoo, Visit the Kapila Theertham.
Evening: Dinner at one of the many restaurants in Tirupati. Options include:
Restaurant A (4.5 stars) - Address A (linkA)
Restaurant B (4.0 stars) - Address B (linkB)
Restaurant C (3.8 stars) - Address C (linkC)
Restaurant D (4.2 stars) - Address D (linkD)
Restaurant E (3.5 stars) - Address E (linkE)
Travel Note: Consider pre-booking transportation to Tirumala.
September 22, 2025 (Weather: Data not available)

Morning/Afternoon: Visit Padmavathi Temple, Explore Chandragiri Fort, Visit ISKCON Temple, Enjoy shopping at local markets.
Evening: Dinner at one of the many restaurants in Tirupati. Options include:
Restaurant F (4.1 stars) - Address F (linkF)
Restaurant G (4.3 stars) - Address G (linkG)
Restaurant H (3.9 stars) - Address H (linkH)
Restaurant I (4.7 stars) - Address I (linkI)
Restaurant J (3.6 stars) - Address J (linkJ)
Travel Note: Consider hiring a local guide for a richer experience.
September 23, 2025 (Weather: Data not available)

Morning: Departure from Tirupati.
Travel Note: Ensure you have sufficient time for travel to the airport/railway station."""    