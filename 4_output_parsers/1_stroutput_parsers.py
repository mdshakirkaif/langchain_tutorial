from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it",
    task="text-generation")

model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(template='write a detailed repot on {topic}',
                         input_variables=['topic'])
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

prompt=template1.invoke({'topic':'black-hole'})

result=model.invoke(prompt)
prompt2=template2.invoke(result.content)
result2=model.invoke(prompt2)

print(result)