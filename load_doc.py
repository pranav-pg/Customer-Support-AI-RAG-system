from pathlib import Path

from src.rag.loader import DocumentLoader
from src.rag.splitter import TextChunker


def test_pdf_page_metadata_survives_chunking():
    pdf_path = Path(
        "data/knowledge_base/policy/customer_support_policy.pdf"
    )

    loader = DocumentLoader()
    documents = loader.load_document(pdf_path)

    # The PDF contains one page.
    assert len(documents) == 1
    assert documents[0].metadata["page"] == 1

    # Split the PDF document into chunks.
    chunker = TextChunker()
    chunks = chunker.split_documents(documents)

    assert chunks, "No chunks were generated."

    # Every chunk must retain its original source and page.
    for chunk in chunks:
        assert chunk.metadata["source"] == "customer_support_policy.pdf"
        assert chunk.metadata["page"] == 1

    print(f"PDF documents: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")
    print("All chunks retained page metadata.")