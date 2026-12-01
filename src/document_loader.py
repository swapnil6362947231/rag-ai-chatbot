
import os
import tempfile

from bs4 import SoupStrainer

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader
)


# Load TXT document
def load_txt(file_path):

    loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


# Load PDF document
def load_pdf(file_path):

    loader = PyPDFLoader(file_path)
    return loader.load()


def load_website(url):
    loader = WebBaseLoader(
        url,
        bs_kwargs={
            "parse_only": SoupStrainer(id="main")
        }
    )

    return loader.load()

# Load multiple uploaded files
def load_uploaded_documents(uploaded_files):

    documents = []

    for uploaded_file in uploaded_files:

        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:

            if suffix == ".pdf":
                docs = load_pdf(temp_path)

            elif suffix == ".txt":
                docs = load_txt(temp_path)

            else:
                continue

            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            documents.extend(docs)

        finally:
            os.remove(temp_path)

    return documents


# Load multiple websites
def load_multiple_websites(urls):

    documents = []

    for url in urls:

        docs = load_website(url)

        documents.extend(docs)

    return documents
