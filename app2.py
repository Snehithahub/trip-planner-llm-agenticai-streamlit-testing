import streamlit as st
import json
from datetime import datetime
# Import your existing code functions and agent
# If everything is in the same file, you can just use them directly

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Trip Planner Chatbot", page_icon="🗺️")

st.title("🗺️ Trip Planner Chatbot")
st.markdown(
    """
Welcome! Enter your trip details below and get a **day-by-day itinerary** with activities, restaurants, and weather.
"""
)

# Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User input box
user_input = st.text_input("Enter your trip request (e.g., 3-day trip to Tirupati for 2 people):")

if st.button("Plan Trip") and user_input:

    # Show in chat
    st.session_state.chat_history.append({"role": "user", "message": user_input})
    st.experimental_rerun()  # To immediately show user input

# Display chat history
for chat in st.session_state.chat_history:
    if chat["role"] == "user":
        st.markdown(f"**You:** {chat['message']}")
    else:
        st.markdown(f"**TripBot:** {chat['message']}")

# -----------------------------
# Process input if given
# -----------------------------
if user_input:
    with st.spinner("Planning your trip... ✈️🏨🍴"):
        try:
            # 1️⃣ Extract trip details
            details = find_trip_details(user_input, model)
            details = fill_trip_times(details)

            # 2️⃣ Fill missing fields interactively using Streamlit text_input
            for field in ["destination", "number_of_people", "estimated_cost"]:
                if not details.get(field):
                    details[field] = st.text_input(f"Please provide your {field}:")

            # 3️⃣ Prepare agent prompt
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

            # 4️⃣ Run agent
            response = agent.run(agent_prompt)

            # 5️⃣ Display in chat history
            st.session_state.chat_history.append({"role": "bot", "message": response})
            st.experimental_rerun()

        except Exception as e:
            st.error(f"Error planning trip: {e}")
