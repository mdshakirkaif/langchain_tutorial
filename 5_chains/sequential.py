from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
import os

temp1=PromptTemplate(template='give detailed summary of {topic}',
                     input_variables=['topic'])

temp2=PromptTemplate(template='give 5 points summary of {text}',
                     input_variables=['text'])

model=ChatOpenAI(api_key=os.getenv("OPENROUTER_API_KEY"),     # your sk-or-v1***
    base_url="https://openrouter.ai/api/v1",
    max_completion_tokens=1000)
parser=StrOutputParser()

chain=temp1| model|parser|temp2|model|parser

print(chain.invoke({'topic':'seduction'}))
chain.get_graph().print_ascii()