import getpass
import os
from langchain.chat_models import init_chat_model
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate


if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter Google Gemini API key: ")

model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")


def web_search(query: str) -> str:
    """
    This is a placeholder for a live search plugin.
    You can replace it with Google Search API / SerpAPI or any other web API.
    """
    # For demo, return a dummy response
    return f"Live search results for '{query}' with attractions, beaches, temples, restaurants, activities, and food in destination"

# Wrap the function as a Tool for the agent
search_tool = Tool(
    name="WebSearch",
    func=web_search,
    description="Use this to search for attractions, restaurants, beaches, temples, activities, and local food in a destination."
)

# Initialize the agent
agent = initialize_agent(
    tools=[search_tool],
    llm=model,
    agent="zero-shot-react-description",
    handle_parsing_errors=True,
    verbose=True
)

# Ask the user for trip details
trip_request = input("Enter your trip request (e.g., 4-day trip to Kerala for 2 people):\n> ")

# Agent prompt (uses the WebSearch tool)
agent_prompt = f"""
Plan a detailed trip itinerary based on this request: {trip_request}
Use WebSearch tool to gather live information about attractions, restaurants, beaches, temples, activities, and food.
Output a structured JSON itinerary, day by day if possible.
"""

# Run the agent
response = agent.run(agent_prompt)
print("\nGenerated Trip Itinerary:\n")
print(response)
