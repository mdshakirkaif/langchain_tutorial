from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatOpenAI(
    model="gpt-4.1",
    api_key=os.getenv("OPENROUTER_API_KEY"),     # your sk-or-v1***
    base_url="https://openrouter.ai/api/v1"      # IMPORTANT
)

response = model.invoke(
    "write me a poem on god",
    temperature=1.5,
    max_completion_tokens=16
)

print(response.content)