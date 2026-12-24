
"""
Document loading module for the customer support RAG pipeline.

Supports PDF, TXT and DOCX files and converts their
contents into standardized LangChain Document objects.
"""

from pathlib import Path
from typing import List
from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader
from src.logger import setup_logger


logger = setup_logger(__name__)
DOCUMENT_METADATA = {
    "refund_faq.txt": {
        "category": "Refund request",
        "document_type": "faq",
        "team": "Billing Team",
        "topics": [
            "refund_process",
            "refund_timeline",
            "cancelled_order",
        ],
    },
    "customer_support_policy.pdf": {
        "category": "all",
        "document_type": "policy",
        "team": "General Support",
        "topics": [
            "support_hours",
            "escalation",
            "priority_sla",
            "support_teams",
            "agent_rules",
        ],
    },
    "refund_policy.txt": {
        "category": "Refund request",
        "document_type": "policy",
        "team": "Billing Team",
        "topics": [
            "refund_eligibility",
            "refund_timeline",
            "damaged_item",
            "shipping_fee",
            "refund_status",
        ],
    },
    "return_policy.txt": {
        "category": "Product inquiry",
        "document_type": "policy",
        "team": "Product Support",
        "topics": [
            "return_window",
            "item_condition",
            "return_process",
            "exchange",
        ],
    },
    "payment_guide.txt": {
        "category": "Billing inquiry",
        "document_type": "guide",
        "team": "Billing Team",
        "topics": [
            "payment_methods",
            "failed_payment",
            "pending_payment",
        ],
    },
    "product_faq.txt": {
        "category": "Product inquiry",
        "document_type": "faq",
        "team": "Product Support",
        "topics": [
            "authenticity",
            "warranty",
            "specifications",
            "stock",
            "reviews",
        ],
    },
    "app_troubleshooting.txt": {
        "category": "Technical issue",
        "document_type": "guide",
        "team": "Technical Support",
        "topics": [
            "app_crash",
            "notifications",
            "login_loop",
            "app_settings",
        ],
    },
    "login_guide.txt": {
        "category": "Technical issue",
        "document_type": "guide",
        "team": "Account Security",
        "topics": [
            "login",
            "password_reset",
        ],
    },
    "password_reset_guide.txt": {
        "category": "Technical issue",
        "document_type": "guide",
        "team": "Account Security",
        "topics": [
            "password_reset",
            "account_lock",
            "otp",
            "identity_verification",
        ],
    },
    "payment_troubleshooting.txt": {
        "category": "Billing inquiry",
        "document_type": "guide",
        "team": "Billing Team",
        "topics": [
            "card_declined",
            "duplicate_charge",
            "payment_reversal",
            "invoice",
        ],
    },
    "historical_resolved_tickets.docx": {
        "category": "all",
        "document_type": "resolved_ticket",
        "team": "General Support",
        "topics": [
            "historical_resolution",
            "billing_issue",
            "account_issue",
            "technical_issue",
            "product_issue",
        ],
    },
}

class DocumentLoader:
    """
    Load and extract text from supported document formats.
    Supported formats:
        - PDF
        - TXT
        - DOCX
    """
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

    def load_document(self, file_path: str | Path) -> List[Document]:
        """
        Load a document and extract its text.

        Args:
            file_path: Path to the document.

        Returns:
            List[Document]: Extracted document sections with source metadata.

        Raises:
            FileNotFoundError: If the document does not exist.
            ValueError: If the file format is unsupported or empty.
            RuntimeError: If document extraction fails.
        """
        path = Path(file_path)

        if not path.exists():
            logger.error("Document not found: %s", path)
            raise FileNotFoundError( f"Document does not exist: {path}")

        if not path.is_file():
            raise ValueError(f"Expected a file, received: {path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            logger.warning("Unsupported document format: %s", extension)
            raise ValueError(f"Unsupported file format: {extension}")

        try:
            if extension == ".pdf":
                page_contents = self._extract_pdf(path)

            elif extension == ".txt":
                text = self._extract_txt(path).strip()
                page_contents=[(None,text)]

            else:
                text = self._extract_docx(path).strip()
                page_contents=[(None,text)]

            base_metadata = {
                "source": path.name,
                "file_path": str(path.resolve()),
                "file_type": extension.lstrip("."),
            }
            base_metadata.update(
                DOCUMENT_METADATA.get(
                    path.name,
                    {
                        "category": "all",
                        "document_type": "general",
                        "team": "General Support",
                        "topics": ["general"],
                    },
                )
            )
            documents:List[Documnet]=[]

            for page_number, text in page_contents:
                if not text.strip():
                    continue

                metadata = base_metadata.copy()

                if page_number is not None:
                    metadata["page"] = page_number

                documents.append(
                    Document(
                        page_content=text,
                        metadata=metadata,
                    )
                )

            if not documents:
                raise ValueError(f"No extractable text found in: {path.name}")

            logger.info(
                "Successfully loaded %s with %d document sections",
                    path.name,
                    len(documents),
            )

            return documents

        except (ValueError, FileNotFoundError):
            raise

        except Exception as error:
            logger.exception("Failed to extract document: %s", path)
            raise RuntimeError(
                f"Failed to load document {path.name}"
            ) from error


    def _extract_pdf(self, path: Path) -> List[tuple[int, str]]:
        """Extract text separately from each PDF page."""

        reader = PdfReader(str(path))
        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if text:
                pages.append((page_number, text))
            else:
                logger.warning(
                    "No text extracted from page %d of %s",
                    page_number,
                    path.name,
                )

        return pages

    def _extract_txt(self, path: Path) -> str:
        """
        Extract text from a TXT file.
        
        Args:
            path: TXT file path.

        Returns:
            str: File contents.
        """
        return path.read_text(encoding="utf-8")


    def _extract_docx(self, path: Path) -> str:
        """
        Extract paragraphs and table contents from a DOCX file.

        Args:
            path: DOCX file path.

        Returns:
            str: Extracted document text.
        """
        docx_file = DocxDocument(str(path))

        content = []

        for paragraph in docx_file.paragraphs:
            if paragraph.text.strip():
                content.append(paragraph.text)

        for table in docx_file.tables:
            for row in table.rows:
                row_text = [
                    cell.text.strip() for cell in row.cells
                ]

                content.append(" | ".join(row_text))

        return "\n".join(content)


    def load_directory(self,directory_path: str | Path,) -> List[Document]:
        """
        Load all supported documents from a directory recursively.

        Individual file failures are logged and skipped so that
        one corrupt file does not prevent other files from loading.

        Args:
            directory_path: Directory containing source documents.

        Returns:
            List[Document]: Successfully loaded documents.

        Raises:
            FileNotFoundError: If the directory does not exist.
            NotADirectoryError: If the path is not a directory.
        """
        directory = Path(directory_path)

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory does not exist: {directory}"
            )

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {directory}"
            )

        documents = []

        for file_path in directory.rglob("*"):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue

            try:
                loaded_documents = self.load_document(file_path)
                documents.extend(loaded_documents)

            except Exception:
                logger.exception("Skipping file after loading failure: %s",file_path,)

        logger.info("Loaded %d documents from %s",len(documents),directory,)

        return documents
