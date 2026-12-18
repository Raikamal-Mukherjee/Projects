import sqlite3
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = "chroma_store"
COLLECTION = "tickets"
DB_PATH = "data/tickets.db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Read resolved tickets from SQLite
db = sqlite3.connect(DB_PATH)
db.row_factory = sqlite3.Row
rows = db.execute("SELECT * FROM tickets WHERE status = 'resolved'").fetchall()
db.close()

#Turn each ticket into a Document
docs = []
for row in rows:
    text = (
        "Issue: " + row["issue_type"] + "\n"
        "Description: " + row["description"] + "\n"
        "Resolution: " + row["resolution"]
    )
    meta = {"ticket_id": row["ticket_id"], "category": row["category"]}
    docs.append(Document(page_content=text, metadata=meta))

print(len(docs), "resolved tickets loaded.")

#Embbed and store in Chroma
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name=COLLECTION,
    persist_directory=CHROMA_DIR,
)

print("Done.", vectorstore._collection.count(), "vectors stored.")