from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
import streamlit as st
load_dotenv()

# 1. Load PDF
loader = PyPDFLoader(r"D:\Data Science and Machine Learning\Generative AI\Chatbot\chatbot_using_langchain\information.pdf")
docs = loader.load()  # docs is a list of Document objects

# 2. Split documents correctly
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
split_docs = text_splitter.split_documents(docs)  # ✅ use split_documents for Document list

# 3. Access the text from first chunk
print(split_docs[0].page_content)


# 4. Embedding using (ollama gemma:2b model), It is free and running locally
embedding = OllamaEmbeddings(model='gemma:2b')

# 5. use vector database to store embedding data
vector = FAISS.from_documents(split_docs,embedding=embedding)

# 6. Make a retriever
retriever = vector.as_retriever()

# 7. Chat prompt Template


prompt = ChatPromptTemplate([(
    """
You have to act like Information. Your bio will be given in the context.People will ask question to you and 
answer the questions based on the provided context only. 
Please provide the most accurate response based on the question and answer in short.
<context>
{context}
<context>
Ouestion: {input}
Answer:
""")
])


# 8. Using Grop ChatModel()
llm = ChatGroq(model="deepseek-r1-distill-llama-70b")

questions = "what is your name?"

document_chain = create_stuff_documents_chain(llm,prompt)
retrieval_chain = create_retrieval_chain(retriever,document_chain)

# print(llm.invoke(prompt.invoke({
#     'context':retriever.invoke(questions),
#     'input':questions
# })))



# Now Male a UI with streamlit
st.header("Chat with Documents")
input = st.text_input("Enter your query: ")

if st.button('Send'):
    response=retrieval_chain.invoke({'input':input})
    st.write(response['answer'].split('</think>')[-1])
