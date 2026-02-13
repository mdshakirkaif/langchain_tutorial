from langchain_core.prompts import ChatPromptTemplate

chat_temp=ChatPromptTemplate([
    ('system','You are a helpful {domain} expert'),
    ('human','Explain in simple terms , what is {topic}')
])

prompt=chat_temp.invoke({'domain':'AI','topic':'Gen AI'})

print(prompt)