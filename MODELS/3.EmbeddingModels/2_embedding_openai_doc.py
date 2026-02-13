from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
load_dotenv()

document=['Delhi is capital of india',
          'kolkata is capital of west bengal',
          'paris is capital of france']

embedding=OpenAIEmbeddings(model='text-embedding-3-large',
                           api_key=os.getenv("OPENROUTER_API_KEY"),
                           base_url="https://openrouter.ai/api/v1",
                           dimensions=10
                           )

result=embedding.embed_documents(document)

print(str(result))