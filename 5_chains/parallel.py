from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
import os

model=ChatOpenAI(api_key=os.getenv("OPENROUTER_API_KEY"),     # your sk-or-v1***
    base_url="https://openrouter.ai/api/v1",
    max_completion_tokens=1000)

pro1=PromptTemplate(template='generate 1 line short summary of {text}',
                     input_variables=['text'])
pro2=PromptTemplate(template='generate 5 quiz questions of {text}',
                     input_variables=['text'])
pro3=PromptTemplate(template='merge both of {notes} and {quiz}',
                     input_variables=['notes','quiz'])
parser=StrOutputParser()
parallel_chain=RunnableParallel({'quiz': pro2|model|parser,
                                 'notes': pro1|model|parser})
merge= pro3|model|parser

chain = parallel_chain|merge

text="""
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.
"""
print(chain.invoke({'text':text}))
chain.get_graph().print_ascii()