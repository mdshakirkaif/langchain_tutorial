from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    task="conversational",
    max_new_tokens=15
)

chat_model = ChatHuggingFace(llm=llm)

result = chat_model.invoke("write a poem on india")
print(result.content)
