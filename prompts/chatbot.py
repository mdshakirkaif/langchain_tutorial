from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage

history=[SystemMessage(content='you are a helpful assistent')]

model=ChatGroq(model='llama-3.1-8b-instant')

while True:
    user_input=input("YOU :")
    if user_input=='exit':
        break
    history.append(HumanMessage(content=user_input))
    result=model.invoke(history)
    history.append(AIMessage(content=result.content))
    print(result.content)
print(history)