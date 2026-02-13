from langchain_openai import OpenAIEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

text_splitter=SemanticChunker(
    OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key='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',
    base_url="https://openrouter.ai/api/v1",
    dimensions=300),breakpoint_threshold_type='standard_deviation',breakpoint_threshold_amount=1
)

text="""
Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.


Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in cities and villages. When such attacks happen, they leave behind pain and sadness. To fight terrorism, we need strong laws, alert security forces, and support from people who care about peace and safety.
"""
result=text_splitter.create_documents([text])
print(len(result))
print(result)
