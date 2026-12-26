
#  loading doc
from langchain_community.document_loaders import YoutubeLoader

#  splitting the doc into small chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

#  vector store
from langchain_community.vectorstores import FAISS

#  Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


#  load variables from env 
from dotenv import load_dotenv


load_dotenv()

embeddings = HuggingFaceEmbeddings()

# llm_api_key

video_url = "https://www.youtube.com/watch?v=sVcwVQRHIc8"

def create_vecto_db_frm_YouTube(video_url: str) -> FAISS:

    # loading the video url
    loader = YoutubeLoader.from_youtube_url(video_url)

     # loading the transcript
    transcript = loader.load()

    #  taking the doc and splitting it into 1000 chunks( context that can be sent to llm api)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)

    #  doc from url
    docs = text_splitter.split_documents(transcript)

    #  storing thr embeddings of doc into vector store db
    #  FAISS does similarity search on the embeddings
    db = FAISS.from_documents(docs, embeddings)

    # return docs
    #  stored the chunks in db
    return db


# print(create_vecto_db_frm_YouTube(video_url))

def get_response_from_Query(db, query,  api_key, k = 4):

    #  Similarity search
    docs = db.similarity_search(query, k = k)

    #  merging all k docs into single doc
    docs_page_content = "".join([doc.page_content for doc in docs])

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",  api_key = api_key )

    prompt = ChatPromptTemplate.from_template(
    
            input_variable= ['question', 'docs'],
    
            template= """"
            Act as a helpful assistant that answers the questions related to the video content using the video transcript.  
            
            Answer the followoing questions: {question} 
            By searcging the following video transcript: {docs} 
            
            Only use the factual information from trannscript o anser the question. 
            
            If the relevant information is not there in the doc to answer the query,
            say "Not enough information to answer the query, share some more details." .
    
            """
        )
    
    parser = StrOutputParser()
    
    #  Chain to place LangChain component together
    chain = prompt | llm | parser
    
    response =  chain.invoke({"question": query, "docs": docs_page_content})

    response = response.replace("\n", "")

    return response, docs
