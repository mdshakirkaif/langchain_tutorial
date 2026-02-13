from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

chat_temp=ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

chat_history=[]

with open('chat_history.txt') as f:
    chat_history.extend(f.readlines())
    
print(chat_history)

prompt=chat_temp.invoke({'chat_history':chat_history,'query':'where is my refund'})
print(prompt)

