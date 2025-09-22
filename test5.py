import getpass
import os
import re
import json
from datetime import datetime, timedelta
from langchain.chat_models import init_chat_model
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate

# --------------------------
# 1️⃣ Initialize Model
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
        - end_date (after 3 days means current date+3)
        - end_time
        - estimated_cost
        - dates
        - number_of_people
        - total_time (in days, hours, or minutes)

        If a detail is missing, return null for it.
        Respond strictly in JSON format.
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
        print("Error parsing response:", e)
        details = {"error": "Invalid JSON from model", "raw": raw_response}
    return details

# --------------------------
# 3️⃣ Fill Missing Times/Dates
# --------------------------
def fill_trip_times(details):
    now = datetime.now()

    # --------------------------
    # Start date & time
    # --------------------------
    # Start time
    if details.get("start_time"):
        try:
            start_time = datetime.strptime(details["start_time"], "%I:%M %p").time()
        except:
            start_time = now.time()
    else:
        start_time = now.time()

    # Start date
    if details.get("start_date"):
        try:
            day = int(re.search(r"\d+", details["start_date"]).group())
            start_date = datetime(now.year, now.month, day, start_time.hour, start_time.minute)
        except:
            start_date = datetime.combine(now.date(), start_time)
    else:
        start_date = datetime.combine(now.date(), start_time)

    details["start_time"] = start_date.strftime("%I:%M %p, %d-%m-%Y")

    # --------------------------
    # End date & time
    # --------------------------
    # Calculate from total_time or end_date
    if details.get("total_time"):
        match = re.search(r"(\d+)", details["total_time"])
        if match:
            days = int(match.group(1))
            end_date = start_date + timedelta(days=days)
        else:
            end_date = start_date
    elif details.get("end_date"):
        try:
            day = int(re.search(r"\d+", details["end_date"]).group())
            end_date = datetime(now.year, now.month, day, 23, 59)
        except:
            end_date = start_date
    else:
        end_date = start_date

    # End time
    if not details.get("end_time"):
        end_date = end_date.replace(hour=23, minute=59)
        details["end_time"] = end_date.strftime("%I:%M %p, %d-%m-%Y")
    else:
        try:
            # If user gave time, parse it
            end_time_parsed = datetime.strptime(details["end_time"], "%I:%M %p")
            end_date = end_date.replace(hour=end_time_parsed.hour, minute=end_time_parsed.minute)
            details["end_time"] = end_date.strftime("%I:%M %p, %d-%m-%Y")
        except:
            details["end_time"] = end_date.strftime("%I:%M %p, %d-%m-%Y")

    return details

# --------------------------
# 4️⃣ WebSearch Tool
# --------------------------
def web_search(query: str) -> str:
    """Placeholder WebSearch tool. Replace with live API for production."""
    return f"Live search results for '{query}' with attractions, beaches, temples, restaurants, activities, and food in destination"

search_tool = Tool(
    name="WebSearch",
    func=web_search,
    description="Use this to search for attractions, restaurants, beaches, temples, activities, and local food in a destination."
)

# --------------------------
# 5️⃣ Initialize Agent
# --------------------------
agent = initialize_agent(
    tools=[search_tool],
    llm=model,
    agent="zero-shot-react-description",
    handle_parsing_errors=True,
    verbose=True
)

# --------------------------
# 6️⃣ Get User Input & Extract Details
# --------------------------
user_input = input("Enter your trip request (e.g., 4-day trip to Kerala for 2 people):\n> ")
details = find_trip_details(user_input, model)
details = fill_trip_times(details)  # auto-fill start/end times

# Only ask for essential info that can’t be inferred
required_fields = ["destination", "number_of_people", "estimated_cost"]
for field in required_fields:
    if not details.get(field):
        value = input(f"⚠️ Please provide your {field}: ")
        details[field] = value if value else None

# --------------------------
# 7️⃣ Agent Prompt with Structured Details
# --------------------------
agent_prompt = f"""
Plan a detailed trip itinerary based on the following trip details:

Destination: {details['destination']}
Start Time: {details['start_time']}
End Time: {details['end_time']}
Dates: {details.get('dates', 'Not provided')}
Number of People: {details['number_of_people']}
Estimated Cost: {details.get('estimated_cost', 'Not provided')}
Total Time: {details.get('total_time', 'Not provided')}

Use WebSearch tool to gather live information about attractions, restaurants, beaches, temples, activities, and food.
Output a structured JSON itinerary, day by day if possible.
"""

# --------------------------
# 8️⃣ Run Agent
# --------------------------
response = agent.run(agent_prompt)
print("\nGenerated Trip Itinerary:\n")
print(response)
"""Generated Trip Itinerary:

```json
{
  "tripName": "Tirupati Pilgrimage",
  "startDate": "2025-09-21",
  "endDate": "2025-09-23",
  "numPeople": 4,
  "budget": 5000,
  "itinerary": [
    {
      "day": 1,
      "date": "2025-09-21",
      "activities": [
        {
          "time": "14:00",
          "description": "Arrive in Tirupati, check into hotel (estimated cost: 1000 for 2 nights)",
          "location": "Hotel in Tirupati (choose based on budget and availability)",
          "cost": 1000
        },
        {
          "time": "16:00",
          "description": "Visit Tirumala Venkateswara Temple (Allow ample time for darshan; book online in advance if possible)",
          "location": "Tirumala Venkateswara Temple",
          "cost": 0 
        },
        {
          "time": "20:00",
          "description": "Dinner at a local restaurant (estimated cost: 500)",
          "location": "Local Restaurant near hotel",
          "cost": 500
        }
      ]
    },
    {
      "day": 2,
      "date": "2025-09-22",
      "activities": [
        {
          "time": "08:00",
          "description": "Breakfast",
          "location": "Hotel or local eatery",
          "cost": 250
        },
        {
          "time": "09:00",
          "description": "Visit Sri Kapileswara Swamy Temple",
          "location": "Sri Kapileswara Swamy Temple",
          "cost": 0
        },
        {
          "time": "11:00",
          "description": "Visit Padmavathi Ammavari Temple",
          "location": "Padmavathi Ammavari Temple",
          "cost": 0
        },
        {
          "time": "13:00",
          "description": "Lunch (estimated cost: 500)",
          "location": "Local restaurant",
          "cost": 500
        },
        {
          "time": "14:00",
          "description": "Explore local markets and shops for souvenirs",
          "location": "Tirupati local markets",
          "cost": 250
        },
        {
          "time": "18:00",
          "description": "Dinner (estimated cost: 500)",
          "location": "Local restaurant",
          "cost": 500
        }
      ]
    },
    {
      "day": 3,
      "date": "2025-09-23",
      "activities": [
        {
          "time": "08:00",
          "description": "Breakfast",
          "location": "Hotel",
          "cost": 250
        },
        {
          "time": "09:00",
          "description": "Departure from Tirupati",
          "location": "Tirupati",
          "cost": 0
        }
      ]
    }
  ],"""