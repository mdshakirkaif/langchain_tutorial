from youtube_transcript_api._api import YouTubeTranscriptApi
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda,RunnableParallel,RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

url='https://www.youtube.com/watch?v=ke3Pb9_oMrg'
def get_video_id(url):
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1]
    else:
        return None
video_id=get_video_id(url)

from youtube_transcript_api import YouTubeTranscriptApi

ytt_api = YouTubeTranscriptApi()
transcript_list = ytt_api.fetch(video_id).to_raw_data()
transcript=' '.join(chunk['text'] for chunk in transcript_list)

text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks=text_splitter.create_documents([transcript])

embedding=OpenAIEmbeddings(model="text-embedding-3-large",
    api_key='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',
    base_url="https://openrouter.ai/api/v1",
    dimensions=300)
vector_store=FAISS.from_documents(chunks,embedding)

retriever=vector_store.as_retriever(search_type='similarity',search_kwargs={'k':4})

llm = ChatOpenAI(
    model="gpt-4.1",
    api_key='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',  # make sure env variable is set
    base_url="https://openrouter.ai/api/v1", max_tokens=1000
)

prompt=PromptTemplate(template='''You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}''',input_variables=['context','question'])

def formst_docs(ret_docs):
    context_text='\n\n'.join(docs.page_content for docs in ret_docs)
    return context_text

parallel_chain=RunnableParallel({
    'context':retriever|RunnableLambda(formst_docs),
    'question':RunnablePassthrough(),
})

parser=StrOutputParser()
main_chain=parallel_chain|prompt|llm|parser

main_chain.invoke('who is Michael Phelps? and what he has done?')