from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

model=ChatGroq(model='llama-3.1-8b-instant')
parser=StrOutputParser()

prompt=PromptTemplate(template='answer the following {question} from \n {text}',
                      input_variables=['question','text'])

url='https://www.amazon.in/Hero-MotoCorp-Motorcycles-Industrial-Ex-Showroom/dp/B0FGY6W29Z/?_encoding=UTF8&pd_rd_w=R9XvY&content-id=amzn1.sym.13fe170f-2614-440c-9b26-6ec5a6de037f&pf_rd_p=13fe170f-2614-440c-9b26-6ec5a6de037f&pf_rd_r=TT3FP4TQH76F71GRDTSA&pd_rd_wg=fTuaw&pd_rd_r=555430be-29f2-49c7-bfa9-0d8cac21d706&ref_=pd_hp_d_btf_ls_gwc_pc_en4_&th=1'
loader=WebBaseLoader(url)
docs=loader.load()

chain=prompt|model|parser
print(chain.invoke({'question':'what is the product','text':docs[0].page_content}))