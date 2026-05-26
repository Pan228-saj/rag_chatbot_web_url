from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
import streamlit as st
from time import sleep


st.subheader("💬Customer support QnA bot")

if "web_loaded" not in st.session_state:
    st.session_state.web_loaded=False

if "vector_db" not in st.session_state:
    st.session_state.vector_db=None    

if "messages" not in st.session_state:
    st.session_state.messages=[]

def process_urls(urls=[]):
    alldocs=[]
    
    print(urls)
    for url in urls:
        loader=WebBaseLoader(web_path=url)
        docs=loader.load()
        alldocs.extend(docs)

    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    docs=splitter.split_documents(alldocs)

    embeddings=HuggingFaceEmbeddings(model="BAAI/bge-small-en")
    vector_db=InMemoryVectorStore.from_documents(documents=docs,embedding=embeddings)

    st.session_state.vector_db=vector_db
    st.session_state.web_loaded=True



if not st.session_state.web_loaded:
    urls=st.text_area(label="Enter website URLs(one per line):")
    if urls:
        with st.spinner("Processing..."):
            process_urls(urls.split())
            st.success("URL processed successfully...")
            sleep(2)
            st.rerun()
if st.session_state.web_loaded  and st.session_state.vector_db:
    for message in st.session_state.messages:
        role=message["role"]
        content=message["content"]
        st.chat_message(role).markdown(content)


    query=st.chat_input("Ask Anything..")

    if query:
        st.session_state.messages.append({"role":"user","content":query})
        st.chat_message("user").markdown(query)
        records=st.session_state.vector_db.similarity_search(query=query,k=6)

        context=""
        for chunk in records:
            context+=chunk.page_content+"\n\n"

        llm=ChatGroq(model="openai/gpt-oss-20b")

        response=llm.invoke(f"Give me final answer for my question based on the provided context,context:{context},question:{query}")
        st.chat_message("ai").markdown(response.content)
        st.session_state.messages.append({"role":"ai","content":response.content})
        


