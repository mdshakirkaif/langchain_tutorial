from langchain_huggingface import HuggingFaceEmbeddings

embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

text="Delhi is capital of india"

document=['Delhi is capital of india',
          'kolkata is capital of west bengal',
          'paris is capital of france']
# vector=embedding.embed_query(text)
vector=embedding.embed_documents(document)

print(str(vector))