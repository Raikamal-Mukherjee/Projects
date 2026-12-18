from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda

CHROMA_DIR = "chroma_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_retriever(k_faq=3, k_tickets=3, k_guides=3):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    def make_retriever(name, k):
        store = Chroma(
            collection_name=name,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
        return store.as_retriever(search_kwargs={"k": k})

    faq = make_retriever("faq", k_faq)
    tickets = make_retriever("tickets", k_tickets)
    guides = make_retriever("guides", k_guides)

    def retrieve(query):
        return faq.invoke(query) + tickets.invoke(query) + guides.invoke(query)

    return RunnableLambda(retrieve)