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

# ---------------------------------
# 1. API Key Input and Backend Initialization
# ---------------------------------
# Use st.text_input to get API keys from the user directly in the app's sidebar
st.sidebar.title("API Keys")
google_api_key = st.sidebar.text_input("Enter your Google Gemini API key:", type="password")
serpapi_key = st.sidebar.text_input("Enter your SerpAPI key:", type="password")
openweather_key = st.sidebar.text_input("Enter your OpenWeatherMap API key:", type="password")

if not (google_api_key and serpapi_key and openweather_key):
    st.info("Please enter your API keys to get started.")
    st.stop()

# Set environment variables for the API keys
os.environ["GOOGLE_API_KEY"] = google_api_key
os.environ["SERPAPI_KEY"] = serpapi_key

# Initialize Gemini model
model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")

# ---------------------------------
# 2. Tool Definitions
# ---------------------------------
def web_search(query: str) -> str:
    params = {
        "engine": "google",
        "q": query,
        "api_key": serpapi_key,
        "num": "10"
    }
    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        info = [f"{r.get('title')}: {r.get('link')}" for r in results.get("organic_results", [])]
        return "\n".join(info)
    except Exception as e:
        return f"Error during web search: {e}"

def get_restaurants(city, num=5):
    query = f"top restaurants in {city}"
    search = GoogleSearch({
        "q": query,
        "location": city,
        "hl": "en",
        "gl": "in",
        "api_key": serpapi_key
    })
    results = search.get_dict()
    local_results = results.get("local_results")
    if not local_results or not isinstance(local_results, list):
        return []

    restaurants = [{
        "name": r.get("title"),
        "address": r.get("address"),
        "rating": r.get("rating"),
        "link": r.get("link")
    } for r in local_results[:num]]
    return restaurants

def get_weather(input_text: str) -> str:
    try:
        m_city = re.search(r"city:\s*([^,]+)", input_text)
        m_date = re.search(r"date:\s*(\d{2}-\d{2}-\d{4})", input_text)
        city = m_city.group(1).strip() if m_city else None
        date = m_date.group(1).strip() if m_date else None
        if not city or not date:
            return "Error: city or date missing"

        url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={openweather_key}&units=metric"
        resp = requests.get(url).json()
        if resp.get("cod") != "200":
            return f"Error fetching weather: {resp.get('message', 'City not found')}"
        
        for item in resp.get("list", []):
            dt_txt = item["dt_txt"].split()[0]
            if dt_txt == datetime.strptime(date, "%d-%m-%Y").strftime("%Y-%m-%d"):
                weather = item["weather"][0]["description"]
                temp = item["main"]["temp"]
                return f"{weather}, {temp}°C"
        return "Weather data not available"
    except Exception as e:
        return f"Error fetching weather: {e}"

# ---------------------------------
# 3. LangChain Agent Setup
# ---------------------------------
search_tool = Tool(name="WebSearch", func=web_search, description="Search for attractions, restaurants, temples, activities, and food in a city")
weather_tool = Tool(name="Weather", func=get_weather, description="Get weather for a city on a specific date. Provide input like 'city: Tirupati, date: 20-09-2025'.")
restaurant_tool = Tool(name="Restaurants", func=get_restaurants, description="Get top restaurants in a city")

agent = initialize_agent(
    tools=[search_tool, weather_tool, restaurant_tool],
    llm=model,
    agent="zero-shot-react-description",
    handle_parsing_errors=True,
    verbose=True
)

# ---------------------------------
# 4. Trip Detail Extraction and Time Filling
# ---------------------------------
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

# ---------------------------------
# 5. Streamlit UI and Logic
# ---------------------------------

st.title("Gemini Trip Planner ✈️")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({"role": "assistant", "content": "Hello! I'm your AI trip planner. Tell me about your trip (e.g., '3-day trip to Tirupati for 2 people')."})

if "trip_details" not in st.session_state:
    st.session_state.trip_details = None

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
user_input = st.chat_input("Start planning your trip...")
if user_input:
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.spinner("Planning your perfect trip..."):
        if not st.session_state.trip_details:
            details = find_trip_details(user_input, model)
            st.session_state.trip_details = fill_trip_times(details)

            if not st.session_state.trip_details.get("destination"):
                st.session_state.messages.append({"role": "assistant", "content": "I couldn't identify the destination. Please provide it, along with the number of people and estimated cost if you haven't already."})
                st.rerun()

        missing_fields = []
        if not st.session_state.trip_details.get("number_of_people"):
            missing_fields.append("number of people")
        if not st.session_state.trip_details.get("estimated_cost"):
            missing_fields.append("estimated cost")

        if missing_fields:
            new_details = find_trip_details(user_input, model)
            for field in new_details:
                if new_details[field]:
                    st.session_state.trip_details[field] = new_details[field]
            
            missing_after_update = [f for f in ["number_of_people", "estimated_cost"] if not st.session_state.trip_details.get(f)]
            
            if missing_after_update:
                response_text = f"Thanks! I still need to know the {', '.join(missing_after_update)}. Please provide them."
                st.session_state.messages.append({"role": "assistant", "content": response_text})
                st.rerun()

        agent_prompt = f"""
        Plan a detailed trip itinerary based on the following trip details:
        Destination: {st.session_state.trip_details['destination']}
        Start Time: {st.session_state.trip_details['start_time']}
        End Time: {st.session_state.trip_details['end_time']}
        Number of People: {st.session_state.trip_details['number_of_people']}
        Estimated Cost: {st.session_state.trip_details.get('estimated_cost', 'Not provided')}

        For each day, fetch:
        - attractions, temples, activities using WebSearch tool
        - top restaurants using Restaurants tool
        - weather using Weather tool

        Output a pointed itinerary day by day with:
        - activities
        - restaurants
        - weather
        - optional travel info (bus/plane/cab)
        
        """
        response_text = agent.run(agent_prompt)

        with st.chat_message("assistant"):
            st.markdown("Here is your generated trip itinerary:")
            try:
                # Safely clean and parse the JSON response
                cleaned_json = re.sub(r"^```(json)?|```$", "", response_text.strip(), flags=re.MULTILINE).strip()
                data = json.loads(cleaned_json)
                itinerary = data["tripItinerary"]
                
                # Display the structured itinerary
                st.subheader(f"Trip to {itinerary['destination']}")
                st.markdown(f"**Dates:** {itinerary['startDate']} to {itinerary['endDate']}")
                st.markdown(f"**People:** {itinerary['numPeople']}")
                st.markdown(f"**Estimated Cost:** ₹{itinerary['estimatedCost']}")
                
                for day in itinerary["days"]:
                    with st.expander(f"**Day {itinerary['days'].index(day) + 1} - {day['date']}**"):
                        st.markdown(f"**Weather:** {day['weather']}")
                        
                        if day.get("activities"):
                            st.markdown("**Activities:**")
                            for activity in day["activities"]:
                                st.write(f"- {activity}")

                        if day.get("restaurants"):
                            st.markdown("**Restaurants:**")
                            for restaurant in day["restaurants"]:
                                st.write(f"- {restaurant}")

                        if day.get("travelInfo"):
                            st.markdown("**Travel Info:**")
                            st.write(day["travelInfo"])
            
            except (json.JSONDecodeError, KeyError) as e:
                # Fallback for when the agent does not return a perfect JSON
                st.code(response_text)
                print(f"Error during JSON parsing: {e}")
            
            # Reset trip details for the next conversation
            st.session_state.trip_details = None
            
        st.session_state.messages.append({"role": "assistant", "content": response_text})
        
        
        """Tirupati Trip Itinerary (September 21st - 23rd, 2025)

Day 1: September 21st, 2025

Arrival: 4:08 PM. Assume arrival at Tirupati Airport/Railway Station. Transfer to hotel (consider pre-booking a taxi or using ride-sharing services).
Weather: Scattered clouds, 31.57°C.
Activities: Check into hotel. Depending on arrival time, consider a light evening activity like a stroll through a local market or a relaxing dinner.
Restaurants: Based on web search results (TripAdvisor, Zomato, etc.), choose from a variety of restaurants offering diverse cuisines. Consider local Andhra Pradesh cuisine. (Example: Select a restaurant based on reviews and preferences from the list provided by WebSearch.)
Optional Travel Info: Taxi/Ride-sharing from airport/railway station to hotel.
Day 2: September 22nd, 2025

Weather: Overcast clouds, 23.48°C.
Activities: Visit the Tirumala Venkateswara Temple (plan for potential queues), explore other temples in Tirupati as listed in the WebSearch results (e.g., Kapila Theertham, Govindaraja Swamy Temple). Consider other attractions mentioned in the WebSearch results. Allocate time based on distance and opening hours.
Restaurants: Choose from various restaurants in Tirupati based on your preferences and location (refer to restaurants listed in the WebSearch results).
Optional Travel Info: Local buses or taxis for travel between temples and attractions.
Day 3: September 23rd, 2025

Weather: (Weather information missing - needs a Weather API call for 23-09-2025) Assume similar weather to Day 2.
Activities: Depending on departure time, visit any remaining attractions or temples. Do some souvenir shopping.
Restaurants: Have a final meal at a restaurant of your choice before departing.
Optional Travel Info: Taxi/Ride-sharing to airport/railway station for departure. Departure by 11:59 PM.
Note: This itinerary is a suggestion and can be customized based on your preferences and the actual weather on September 23rd. The Restaurants tool needs improvement to provide reliable restaurant suggestions. The estimated cost of ₹5000 needs to be considered when selecting accommodation and activities. Pre-booking accommodation and potentially temple tickets is advisable, especially during peak season.





gemini ui

"""