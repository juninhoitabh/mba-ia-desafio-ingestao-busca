import sys

from config import ConfigError, load_settings
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.exc import DBAPIError


def ingest_pdf():
    settings = load_settings(
        "OPENAI_API_KEY",
        "OPENAI_EMBEDDING_MODEL",
        "DATABASE_URL",
        "PG_VECTOR_COLLECTION_NAME",
        "PDF_PATH",
    )
    pages = PyPDFLoader(settings["PDF_PATH"]).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(pages)
    PGVector.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(model=settings["OPENAI_EMBEDDING_MODEL"]),
        collection_name=settings["PG_VECTOR_COLLECTION_NAME"],
        connection=settings["DATABASE_URL"],
        # docker-compose creates the extension
        create_extension=False,
        # replaces the previous ingestion instead of duplicating it
        pre_delete_collection=True,
    )
    return len(chunks)


def main():
    try:
        total = ingest_pdf()
    except ConfigError as error:
        sys.exit(f"Erro: {error}")
    except DBAPIError as error:
        sys.exit(f"Erro ao acessar o banco de dados: {error.orig}")
    print(f"Ingestão concluída: {total} chunks armazenados.")


if __name__ == "__main__":
    main()
