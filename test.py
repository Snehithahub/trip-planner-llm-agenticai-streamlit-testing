import getpass
import os
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
import re
import json
import hashlib
from pinecone import Pinecone
import feedparser
from sentence_transformers import SentenceTransformer
import requests
from bs4 import BeautifulSoup
from feedgen.feed import FeedGenerator

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter Google Gemini API key: ")

model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")


def find_all_Details(user_input, model):
    prompt_template = PromptTemplate(
        input_variables=["user_input"],
        template="""
        Extract the following details from the user input:
        - destination
        - start_time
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


pc = Pinecone(api_key="pcsk_6YmUVi_5BWtx3JNDdYZM95ZyWR4gSYt5DoVwRenGgnXcAXQ34BcU8ro7Jdu22MHvafaRvn")  
index_name = "trip-kerala-rss"

if index_name not in [idx.name for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,  
        metric="cosine",
        spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
    )
urls = [
    "https://www.keralatourism.org/rss.xml",
    "https://www.trawell.in/kerala/rss.xml",
    "https://www.lonelyplanet.com/india/kerala/rss",
    "https://www.traveltriangle.com/blog/rss"
]
index = pc.Index(index_name)
embeddings_model = SentenceTransformer("all-MiniLM-L6-v2")


def hash_url(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()

def generate_rss_from_urls(urls, feed_title="Trip Attractions"):
    fg = FeedGenerator()
    fg.title(feed_title)
    fg.link(href=urls[0])
    fg.description(f'Updated attractions from {len(urls)} URLs')

    for url in urls:
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.text, 'html.parser')
            links = soup.find_all('a', href=True)
            for a in links[:15]:  
                title = a.text.strip()
                href = a['href'].strip()
                if not title or not href:
                    continue
                fe = fg.add_entry()
                fe.title(title)
                fe.link(href=href if href.startswith("http") else url.split('/')[2] + href)
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")

    rssfeed = fg.rss_str(pretty=True)
    return rssfeed


def rss_to_pinecone(rssfeed):
    feed = feedparser.parse(rssfeed)
    for entry in feed.entries:
        article_id = hash_url(entry.link)
        title = entry.title
        summary = entry.get("summary", "")
        link = entry.link

        text_to_embed = f"{title}. {summary}"
        vector = embeddings_model.encode(text_to_embed).tolist()

        # Upsert into Pinecone
        index.upsert([(article_id, vector, {"title": title, "summary": summary, "link": link})])

    stats = index.describe_index_stats()
    print(f"RSS feed ingested! Total entries: {stats['total_vector_count']}")


user_input = "I want to plan a trip from Hyderabad to Kerala"
details = find_all_Details(user_input, model)
print(details)
required_fields = ["destination", "start_time", "end_time", "dates", "number_of_people"]

for field in required_fields:
    if not details.get(field):
        value = input(f"⚠️ Please provide your {field}: ")
        details[field] = value if value else None 
        
    
print("Fetching and ingesting Kerala attractions...")
rssfeed = generate_rss_from_urls(urls)
rss_to_pinecone(rssfeed)

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a smart trip planner assistant. Use ONLY the context below (places, activities, food, restaurants, beaches, temples) to answer the user query.
If information is missing, say you don’t know.

Context:
{context}

Question:
{question}

Answer in structured JSON, with day-by-day itinerary if possible.
"""
)

def ask_trip_bot(question: str, top_k=5):
    q_vector = embeddings_model.encode([question])[0].tolist()
    results = index.query(vector=q_vector, top_k=top_k, include_metadata=True)
    if not results.get("matches"):
        return "I couldn’t find anything relevant in the trip data."

    # Combine the retrieved entries as context
    context = " ".join([
        m["metadata"]["text"] if "text" in m["metadata"] else f"{m['metadata']['title']}: {m['metadata']['summary']}" 
        for m in results["matches"]
    ])

    final_prompt = prompt_template.format(context=context, question=question)
    response = model.invoke(final_prompt)
    return response.content


query = f"Plan a trip for {details['number_of_people']} people to {details['destination']} from {details['start_time']} to {details['end_time']}. Include beaches, temples, restaurants, and activities."
itinerary = ask_trip_bot(query)

print("\nGenerated Trip Itinerary:")
print(itinerary)
