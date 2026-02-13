from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain.output_parsers import StructuredOutputParser,ResponseSchema
from langchain_core.prompts import PromptTemplate
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it",
    task="text-generation")

model=ChatHuggingFace(llm=llm)

schema=[ResponseSchema(name='Fact1',description='Fact 1 about the topic'),
        ResponseSchema(name='Fact2',description='Fact 2 about the topic'),
        ResponseSchema(name='Fact3',description='Fact 3 about the topic'),]
parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(template='give 3 facts about {topic} \n {format_instruction}',
                        input_variables=['topic'],
                        partial_variables={'format_instruction':parser.get_format_instructions()})

# prompt=template.invoke({'topic':'seduction'})
# result=model.invoke(prompt)
# finial_result=parser.parse(result.content)
# print(finial_result)

chain=template|model|parser
result=chain.invoke({'topic':'casinova'})
print(result)
print(type(result))
