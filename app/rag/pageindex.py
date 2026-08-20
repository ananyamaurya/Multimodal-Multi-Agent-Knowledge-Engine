from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers.ensemble import EnsembleRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
import logging

import os

logger = logging.getLogger(__name__)


def build_page_index(documents):
    """Build a Hybrid Retriever (BM25 + FAISS Vector Search) with a Reranker.

    Args:
        documents: List of LangChain Document objects (chunks).

    Returns:
        A ContextualCompressionRetriever instance, or None if no documents are provided.
    """
    if not documents:
        logger.warning("No documents provided for hybrid index.")
        return None

    logger.info(f"Building Hybrid Index from {len(documents)} chunks...")
    
    # 1. BM25 Retriever (Keyword matching)
    logger.info("Initializing BM25 retriever...")
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 15

    # 2. Vector Store Retriever (Semantic matching)
    logger.info("Initializing HuggingFace Embeddings (BAAI/bge-small-en-v1.5)...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    faiss_path = os.environ.get("DOCS_PATH", "/docs") + "/faiss_index"
    
    if os.path.exists(faiss_path):
        logger.info(f"Loading existing FAISS vector store from {faiss_path}...")
        vectorstore = FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)
    else:
        total_chunks = len(documents)
        logger.info(f"Building FAISS vector store for {total_chunks} chunks. This might take a few minutes...")
        
        batch_size = 500
        vectorstore = None
        
        for i in range(0, total_chunks, batch_size):
            batch = documents[i:i + batch_size]
            if vectorstore is None:
                vectorstore = FAISS.from_documents(batch, embeddings)
            else:
                vectorstore.add_documents(batch)
            processed = min(i + batch_size, total_chunks)
            logger.info(f"Processed {processed}/{total_chunks} chunks ({(processed/total_chunks)*100:.1f}%)...")
            
        logger.info(f"Saving FAISS vector store to {faiss_path}...")
        vectorstore.save_local(faiss_path)
        
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

    # 3. Ensemble Retriever
    logger.info("Combining into EnsembleRetriever...")
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )

    # 4. Reranker
    logger.info("Initializing Cross-Encoder Reranker (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
    model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=model, top_n=5)
    
    logger.info("Wrapping in ContextualCompressionRetriever...")
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever
    )

    logger.info("Hybrid page index with reranker built successfully!")
    return compression_retriever
