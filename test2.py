import getpass
import os
import hashlib
import json
import requests
from bs4 import BeautifulSoup
from feedgen.feed import FeedGenerator
import feedparser

from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from langchain.agents import Tool, initialize_agent, AgentType
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

# --------------------------
# Gemini setup
# --------------------------
if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter Google Gemini API key: ")

model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")

# --------------------------
# Pinecone setup
# --------------------------
pc = Pinecone(api_key="pcsk_6YmUVi_5BWtx3JNDdYZM95ZyWR4gSYt5DoVwRenGgnXcAXQ34BcU8ro7Jdu22MHvafaRvn")
index_name = "trip-attractions"

if index_name not in [idx.name for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
    )
index = pc.Index(index_name)
embeddings_model = SentenceTransformer("all-MiniLM-L6-v2")

def hash_url(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()

# --------------------------
# Tool 1: Scrape URLs
# --------------------------
def scrape_urls(urls: str):
    """Scrape attractions from a comma-separated list of URLs."""
    urls = urls.split(",")
    entries = []
    for url in urls:
        try:
            response = requests.get(url.strip(), timeout=10)
            soup = BeautifulSoup(response.text, 'html.parser')
            # Generic: find all links (can customize per site)
            links = soup.find_all('a', href=True)
            for a in links[:20]:
                title = a.text.strip()
                href = a['href'].strip()
                if title and href:
                    entries.append({
                        "title": title,
                        "link": href if href.startswith("http") else "https://" + url.split('/')[2] + href,
                        "summary": ""
                    })
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
    return entries

# --------------------------
# Tool 2: Ingest into Pinecone
# --------------------------
def ingest_pinecone(entries: list):
    """Embed entries and upsert into Pinecone."""
    items = []
    for entry in entries:
        text = f"{entry['title']}. {entry.get('summary','')}"
        vector = embeddings_model.encode(text).tolist()
        article_id = hash_url(entry["link"])
        items.append((article_id, vector, {"title": entry["title"], "summary": entry.get("summary",""), "link": entry["link"]}))
    index.upsert(items)
    stats = index.describe_index_stats()
    return f"Pinecone ingestion done. Total vectors: {stats['total_vector_count']}"

# --------------------------
# Tool 3: Query Pinecone
# --------------------------
def query_pinecone(question: str, top_k: int = 5):
    """Retrieve top-k relevant entries from Pinecone."""
    q_vector = embeddings_model.encode([question])[0].tolist()
    results = index.query(vector=q_vector, top_k=top_k, include_metadata=True)
    if not results.get("matches"):
        return "No relevant entries found."
    context = " ".join([
        m["metadata"]["text"] if "text" in m["metadata"] else f"{m['metadata']['title']}: {m['metadata']['summary']}"
        for m in results["matches"]
    ])
    return context

# --------------------------
# Define agent tools
# --------------------------
tools = [
    Tool(
        name="ScrapeURLs",
        func=scrape_urls,
        description="Given a comma-separated list of URLs, scrape titles and links of attractions."
    ),
    Tool(
        name="IngestPinecone",
        func=ingest_pinecone,
        description="Given a list of entries (title, link, summary), embed them and store in Pinecone."
    ),
    Tool(
        name="QueryPinecone",
        func=query_pinecone,
        description="Given a user query, return top relevant attraction info from Pinecone."
    )
]

# --------------------------
# Initialize agent
# --------------------------
agent = initialize_agent(
    tools=tools,
    llm=model,
    agent_type=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)

# --------------------------
# User interaction
# --------------------------
if __name__ == "__main__":
    user_input = input("Enter your trip request (e.g., 4-day trip to Kerala for 2 people):\n> ")

    urls = [
        "https://www.holidify.com/state/kerala/top-destinations-places-to-visit.html",
        "https://www.tripadvisor.in/Attractions-g297631-Activities-Kerala.html"
    ]
    urls_str = ",".join(urls)

    # The agent orchestrates scraping → ingestion → itinerary generation
    agent.run(f"""
    Step 1: Scrape the following URLs: {urls_str}
    Step 2: Ingest the scraped entries into Pinecone.
    Step 3: Using the top attractions from Pinecone, create a structured day-by-day itinerary for this request: "{user_input}"
    """)
