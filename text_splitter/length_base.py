from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader=PyPDFLoader(file_path='dl-curriculum.pdf')
docs=loader.load()

text_split=CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0,
    separator=''
)

result=text_split.split_documents(docs)
print(len(result))
print(result[0].page_content)