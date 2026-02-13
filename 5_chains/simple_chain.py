# from langchian_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()
import os

template=PromptTemplate(template='generate 5 facts about {topic}',
                        input_variables=['topic'])

parser=StrOutputParser()

model=ChatOpenAI(model="gpt-4.1",
    api_key=os.getenv("OPENROUTER_API_KEY"),     # your sk-or-v1***
    base_url="https://openrouter.ai/api/v1",
    max_completion_tokens=1000 )

chain = template|model|parser
print(chain.invoke({'topic':'money'}))

chain.get_graph().print_ascii()


