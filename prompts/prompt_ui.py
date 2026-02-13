from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
import streamlit as st
import os
from langchain_core.prompts import PromptTemplate,load_prompt

st.header("Reasearch tool")

model = ChatOpenAI(
    model="gpt-4.1",
    api_key=os.getenv("OPENROUTER_API_KEY"),     # your sk-or-v1***
    base_url="https://openrouter.ai/api/v1",
    max_completion_tokens=200         # IMPORTANT
)
paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template=load_prompt('template.json')
# prompt=template.invoke({
#     'paper_input':paper_input,
#     'style_input':style_input,
#     "length":length_input
#     }
# )

if st.button("Summarize"):
    chain= template |model
    result=chain.invoke({
    'paper_input':paper_input,
    'style_input':style_input,
    "length":length_input
    })
    # result=model.invoke(prompt,max_completion_tokens=200)
    st.write(result.content)