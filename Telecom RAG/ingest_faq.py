#Ingests data/faq.csv into 'faq' Chroma database
import pandas as pd
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = "Chroma_store" #folder where chroma saves data in disk
COLLECTION = "faq" 
CSV_PATH = "data/faq.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2" #hugging face embedding model

docs = []
df = pd.read_csv(CSV_PATH)

for i in range(len(df)):#iterating for each row in faq.csv
 text = "Q: " + df["question"][i] + "\nA: " + df["answer"][i]
 meta = {"category": df["category"][i], "faq_id": str(df["id"][i])}
 docs.append(Document(page_content=text, metadata=meta))

print(len(docs), "FAQ entries loaded.")

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)#loading the all-MiniLM-L6-v2 model into memory

vectorstore = Chroma.from_documents(
documents=docs,
embedding=embeddings,
collection_name=COLLECTION,
persist_directory=CHROMA_DIR,
)

print("Done.", vectorstore._collection.count(), "vectors stored.")