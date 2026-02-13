from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-flash-latest"   # FIXED MODEL NAME
)

result = model.invoke("What is the capital of India?")
print(result.content)

# import google.generativeai as genai
# from dotenv import load_dotenv
# import os

# load_dotenv()

# genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# for m in genai.list_models():
#     print(m.name, " | supports generate_content:", "generateContent" in str(m))
