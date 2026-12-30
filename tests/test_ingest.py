import hashlib
import io
import os
import random
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import context
import ingest
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine, text

SETTINGS = {
    "OPENAI_API_KEY": "secret-key",
    "OPENAI_EMBEDDING_MODEL": "fake-embedding",
    "PG_VECTOR_COLLECTION_NAME": "unused",
    "PDF_PATH": str(context.ROOT / "document.pdf"),
}


class FakeEmbeddings(Embeddings):
    def embed_query(self, text):
        generator = random.Random(hashlib.sha256(text.encode()).hexdigest())
        return [generator.random() for _ in range(1536)]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class FailingEmbeddings(FakeEmbeddings):
    def embed_documents(self, texts):
        raise RuntimeError("embedding service unavailable")


class IngestPdfIntegrationTest(unittest.TestCase):
    def setUp(self):
        load_dotenv(context.ROOT / ".env")
        self.database_url = os.environ["DATABASE_URL"]
        self.collection = f"test_{uuid.uuid4()}"
        environment = {
            **SETTINGS,
            "DATABASE_URL": self.database_url,
            "PG_VECTOR_COLLECTION_NAME": self.collection,
        }
        environment_patch = patch.dict(os.environ, environment)
        environment_patch.start()
        self.addCleanup(environment_patch.stop)
        self.engine = create_engine(self.database_url)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.delete_collection)

    def delete_collection(self):
        PGVector(
            embeddings=FakeEmbeddings(),
            collection_name=self.collection,
            connection=self.database_url,
            create_extension=False,
        ).delete_collection()

    def ingest_with(self, embeddings):
        with patch.object(ingest, "OpenAIEmbeddings", return_value=embeddings):
            return ingest.ingest_pdf()

    def stored_rows(self):
        query = text(
            "SELECT e.document, e.embedding::text FROM langchain_pg_embedding e "
            "JOIN langchain_pg_collection c ON c.uuid = e.collection_id "
            "WHERE c.name = :name ORDER BY e.document"
        )
        with self.engine.connect() as connection:
            return [tuple(row) for row in connection.execute(query, {"name": self.collection})]

    def expected_chunks(self):
        pages = PyPDFLoader(SETTINGS["PDF_PATH"]).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        return [chunk.page_content for chunk in splitter.split_documents(pages)]

    def test_reingestion_replaces_chunks_without_duplicating(self):
        self.assertEqual(self.ingest_with(FakeEmbeddings()), 67)
        first = self.stored_rows()
        self.assertEqual(self.ingest_with(FakeEmbeddings()), 67)

        self.assertEqual(len(first), 67)
        self.assertEqual(self.stored_rows(), first)
        self.assertCountEqual([document for document, _ in first], self.expected_chunks())
        for document, vector in first:
            stored = [float(value) for value in vector.strip("[]").split(",")]
            expected = FakeEmbeddings().embed_query(document)
            self.assertEqual(len(stored), len(expected))
            self.assertLess(max(abs(a - b) for a, b in zip(stored, expected)), 1e-5)

    def test_embedding_failure_preserves_previous_chunks(self):
        self.ingest_with(FakeEmbeddings())
        before = self.stored_rows()

        with self.assertRaisesRegex(RuntimeError, "embedding service unavailable"):
            self.ingest_with(FailingEmbeddings())

        self.assertEqual(len(before), 67)
        self.assertEqual(self.stored_rows(), before)


class IngestCommandTest(unittest.TestCase):
    def run_main(self, environment):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("config.load_dotenv"),
            patch.object(ingest, "OpenAIEmbeddings", return_value=FakeEmbeddings()),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exit_context,
        ):
            ingest.main()
        return str(exit_context.exception.code)

    def test_names_every_missing_variable(self):
        message = self.run_main({"OPENAI_API_KEY": "secret-key", "PDF_PATH": ""})

        for name in (
            "OPENAI_EMBEDDING_MODEL",
            "DATABASE_URL",
            "PG_VECTOR_COLLECTION_NAME",
            "PDF_PATH",
        ):
            self.assertIn(name, message)
        self.assertNotIn("OPENAI_API_KEY", message)

    def test_reports_unavailable_database_without_secrets(self):
        message = self.run_main(
            {
                **SETTINGS,
                "DATABASE_URL": "postgresql+psycopg://user:secret-password@127.0.0.1:1/rag",
            }
        )

        self.assertIn("banco de dados", message)
        self.assertIn("127.0.0.1", message)
        self.assertNotIn("secret", message)


if __name__ == "__main__":
    unittest.main()
