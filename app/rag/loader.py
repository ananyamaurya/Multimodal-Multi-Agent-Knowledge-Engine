import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)

def load_documents(path: str):
    """Load PDF and Markdown documents from the specified directory.

    This function loads documents from the directory configured via DOCS_PATH (default: "docs_md").
    The docs_md/ folder is the preferred location for document sources and supports both PDF
    and Markdown files. For backward compatibility, the system also supports loading PDF files
    from the root directory while Markdown files are loaded recursively from all subdirectories.

    - PDF files: each page becomes one Document object (no chunking)
    - Markdown files: each file becomes one Document, including from subdirectories
    """
    docs = []

    if not os.path.exists(path):
        logger.warning(f"Documents path {path} does not exist. Starting with empty document store.")
        return []

    # Load PDFs from root directory
    for file in os.listdir(path):
        if file.endswith(".pdf"):
            try:
                file_path = os.path.join(path, file)
                loader = PyPDFLoader(file_path)
                pdf_docs = loader.load()
                
                # Enhance metadata with source filename and page info
                for doc in pdf_docs:
                    doc.metadata['source_file'] = file
                    doc.metadata['page_num'] = doc.metadata.get('page', 0) + 1
                    # Add page reference to content for better retrieval
                    page_prefix = f"[{file} - Page {doc.metadata['page_num']}]\n"
                    doc.page_content = page_prefix + doc.page_content
                
                docs.extend(pdf_docs)
                logger.info(f"Loaded PDF: {file} ({len(pdf_docs)} pages)")
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")

    # Load Markdown files from root and subdirectories
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".md"):
                try:
                    file_path = os.path.join(root, file)
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                    
                    if not content.strip():
                        continue
                    
                    # Determine relative path for source info
                    rel_path = os.path.relpath(file_path, path)
                    
                    doc = Document(
                        page_content=f"[{rel_path}]\n{content}",
                        metadata={
                            'source_file': rel_path,
                            'source': file_path,
                            'page_num': 1,
                            'format': 'markdown'
                        }
                    )
                    docs.append(doc)
                    logger.info(f"Loaded Markdown: {rel_path}")
                except Exception as e:
                    logger.error(f"Error loading {file}: {e}")

    if not docs:
        logger.warning("No documents loaded. QA agent will have no context.")
        return []

    logger.info("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)

    pdf_count = sum(1 for d in docs if d.metadata.get('format') != 'markdown')
    md_count = sum(1 for d in docs if d.metadata.get('format') == 'markdown')
    logger.info(f"Loaded {len(docs)} original documents ({pdf_count} PDF pages + {md_count} Markdown files)")
    logger.info(f"Created {len(chunks)} chunks from original documents.")
    return chunks

