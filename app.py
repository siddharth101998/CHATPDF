import json
import os
import sys
import boto3
import streamlit as st

 ## Titan embeddings Model to generate Embeddings

from langchain_aws.embeddings import BedrockEmbeddings
from langchain_aws.llms import BedrockLLM

 ## Data Ingestion

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader

 ## Vector Embeddings And Vector Store

from langchain_community.vectorstores import FAISS

 ## LLM Models
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA

 ##bedrock Clients
bedrock=boto3.client(service_name="bedrock-runtime")
bedrock_embeddings=BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0",client=bedrock)


## Data ingestion 
def data_ingestion():
    loader=PyPDFDirectoryLoader("data")
    documents=loader.load()

    # Character split
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=10000,chunk_overlap=1000)
    docs=text_splitter.split_documents(documents)
    return docs

##Vector Embeddings and vector store

def get_vector_store(docs):
    vectorstore_faiss=FAISS.from_documents(
        docs,
        bedrock_embeddings
    )
    vectorstore_faiss.save_local("faiss_index")

def get_claude_llm():
    #create Anthropic Model
    llm=BedrockLLM(model_id="us.anthropic.claude-3-5-haiku-20241022-v1:0",client=bedrock,
                model_kwargs={'max_tokens':512})
    return llm

def get_llama4_llm():
    #create Llama Model
    llm=BedrockLLM(model_id="us.meta.llama4-maverick-17b-instruct-v1:0",
                client=bedrock,model_kwargs={'max_gen_len':512})
    return llm

prompt_template= """
 Human :use the Following pieces of context to provide a
 concise answer to the question at the end but atleast 
 summarize with 250 words with detailed explantions.If 
 you don't know the answer , just say that you don't know 
 dont try to make up an answer
 <context>
 {context}
 </context>

 Question: {question}

 Assistant: """

PROMPT=PromptTemplate(
    template=prompt_template, input_variables=["context","question"]
 )

def get_response_llm(llm, vectorstore_faiss,query):
    qa= RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore_faiss.as_retriever(
            search_type="similarity",search_kwargs={"k":3}
        ),
        return_source_documents=True,
        chain_type_kwargs={'prompt':PROMPT}
    )
    answer=qa({"query":query})
    return answer['result']

def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using AWS Bedrock")

    user_question= st.text_input("Ask a Question from the PDF files")

    with st.sidebar:
        st.title("Update or Create Vector Store:")

        if st.button("Vector Update"):
            with st.spinner("Processing... "):
                docs=data_ingestion()
                get_vector_store(docs)
                st.success("Done")
    
    if st.button("Claude Output"):
        with st.spinner("Processing"):
            faiss_index=FAISS.load_local("faiss_index",bedrock_embeddings,
            allow_dangerous_deserialization=True, )
            llm=get_claude_llm()

            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")

    if st.button("llama Output"):
        with st.spinner("Processing"):
            faiss_index=FAISS.load_local("faiss_index",bedrock_embeddings,
            allow_dangerous_deserialization=True, )
            llm=get_llama4_llm()

            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")

if __name__ == "__main__":
    main()