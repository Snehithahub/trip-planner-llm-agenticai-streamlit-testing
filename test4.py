import getpass
import os
import re
import json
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
        - end_date(after 3 days means current date+3)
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
# 3️⃣ WebSearch Tool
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
# 4️⃣ Initialize Agent
# --------------------------
agent = initialize_agent(
    tools=[search_tool],
    llm=model,
    agent="zero-shot-react-description",
    handle_parsing_errors=True,
    verbose=True
)

# --------------------------
# 5️⃣ Get User Input & Extract Details
# --------------------------
user_input = input("Enter your trip request (e.g., 4-day trip to Kerala for 2 people):\n> ")
details = find_trip_details(user_input, model)

# Fill missing required fields interactively
required_fields = ["destination", "start_time", "number_of_people","estimated_cost"]
from datetime import datetime, timedelta
import re

def fill_trip_times(details):
    now = datetime.now()

    # --------------------------
    # Start date & time
    # --------------------------
    if details.get("start_time"):
        try:
            start_time = datetime.strptime(details["start_time"], "%I:%M %p").time()
        except:
            start_time = now.time()
    else:
        start_time = now.time()

    if details.get("dates"):
        try:
            day = int(re.search(r"\d+", details["dates"]).group())
            start_date = datetime(now.year, now.month, day, start_time.hour, start_time.minute)
        except:
            start_date = datetime.combine(now.date(), start_time)
    else:
        start_date = datetime.combine(now.date(), start_time)

    details["start_time"] = start_date.strftime("%I:%M %p, %d-%m-%Y")

    # --------------------------
    # End date & time
    # --------------------------
    if details.get("total_time"):
        match = re.search(r"(\d+)", details["total_time"])
        if match:
            days = int(match.group(1))
            end_date = start_date + timedelta(days=days)
        else:
            end_date = start_date
    elif details.get("end_time"):
        try:
            end_date = datetime.strptime(details["end_time"], "%I:%M %p, %d-%m-%Y")
        except:
            end_date = start_date
    else:
        end_date = start_date

    if not details.get("end_time"):
        # default to 11:59 PM
        end_date = end_date.replace(hour=23, minute=59)
        details["end_time"] = end_date.strftime("%I:%M %p, %d-%m-%Y")
    else:
        details["end_time"] = details["end_time"]

    return details

for field in required_fields:
    if not details.get(field):
        value = input(f"⚠️ Please provide your {field}: ")
        details[field] = value if value else None

# --------------------------
# 6️⃣ Agent Prompt with Structured Details
# --------------------------
agent_prompt = f"""
Plan a detailed trip itinerary based on the following trip details:

Destination: {details['destination']}
Start Time: {details['start_time']}
End Time: {details['end_time']}
Dates: {details['dates']}
Number of People: {details['number_of_people']}
Estimated Cost: {details.get('estimated_cost', 'Not provided')}
Total Time: {details.get('total_time', 'Not provided')}

Use WebSearch tool to gather live information about attractions, restaurants, beaches, temples, activities, and food.
Output a structured JSON itinerary, day by day if possible.
"""

# --------------------------
# 7️⃣ Run Agent
# --------------------------
response = agent.run(agent_prompt)
print("\nGenerated Trip Itinerary:\n")
print(response)
