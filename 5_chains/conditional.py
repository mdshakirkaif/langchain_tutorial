from langchain_groq import ChatGroq
from pydantic import BaseModel,Field
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from typing import Literal
from langchain_core.runnables import RunnableBranch,RunnableLambda,RunnableParallel
load_dotenv()

model=ChatGroq(model='llama-3.1-8b-instant')

class Feedback(BaseModel):
    sentiment: Literal['positive','negative']= Field(description='give sentiment of feedback')
    
parser1=PydanticOutputParser(pydantic_object=Feedback)
parser2=StrOutputParser()

prompt1=PromptTemplate(template='Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}',
                       input_variables=['feedback'],
                       partial_variables={'format_instruction':parser1.get_format_instructions()})

first=prompt1|model|parser1
prompt2=PromptTemplate(template='write appropriate responce for this positive feedback \n{feedback}',
                       input_variables=['feedback'])
prompt3=PromptTemplate(template='write appropriate responce for this negative feedback \n{feedback}',
                       input_variables=['feedback'])


condition=RunnableBranch(
    (lambda x:x.sentiment =='positive',prompt2|model|parser2),
    (lambda x:x.sentiment =='negative',prompt3|model|parser2),
    RunnableLambda(lambda x: 'could not find sentiment')
)

chain=first|condition
print(chain.invoke({'feedback':'This phone has bad sound exprence'}))
chain.get_graph().print_ascii()
