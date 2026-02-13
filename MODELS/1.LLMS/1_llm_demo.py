from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm=OpenAI(model='gpt-3.5-turbo')

result=llm.invoke("give me 5 books on money")

print(result)