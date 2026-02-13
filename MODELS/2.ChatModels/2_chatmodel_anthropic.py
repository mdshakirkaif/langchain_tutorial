from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model=ChatAnthropic("")

result=model.invoke('What is the capital of india')

print(result.content)