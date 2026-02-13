from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it",
    task="text-generation")

model=ChatHuggingFace(llm=llm)

parser=JsonOutputParser()

template=PromptTemplate(template='give me 5 facts about {topic} \n {format_instruction}',
                      input_variables=['topic'],
                      partial_variables={'format_instruction': parser.get_format_instructions()})

# prompt =template.invoke({'black hole'})

# result=model.invoke(prompt)

# finial_result=parser.parse(result.content)

# print(finial_result)
chain=template|model|parser

result=chain.invoke({'black hole'})
print(result)
print(type(result))        #pyhton treat json as dict