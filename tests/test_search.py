import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

import context
import search
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ENVIRONMENT = {
    "OPENAI_API_KEY": "secret-key",
    "OPENAI_EMBEDDING_MODEL": "fake-embedding",
    "OPENAI_CHAT_MODEL": "fake-chat",
    "DATABASE_URL": "postgresql+psycopg://user:secret-password@127.0.0.1:1/rag",
    "PG_VECTOR_COLLECTION_NAME": "documents",
}


class SearchPromptTest(unittest.TestCase):
    def ask(self, results, question):
        store = MagicMock()
        store.similarity_search_with_score.return_value = results
        prompts = []

        def answer(prompt):
            prompts.append(prompt.to_string())
            return AIMessage(content="resposta da LLM")

        with (
            patch.dict(os.environ, ENVIRONMENT, clear=True),
            patch("config.load_dotenv"),
            patch.object(search, "PGVector", return_value=store),
            patch.object(search, "ChatOpenAI", return_value=RunnableLambda(answer)),
        ):
            response = search.search_prompt().invoke(question)

        store.similarity_search_with_score.assert_called_once_with(question, k=10)
        self.assertEqual(len(prompts), 1)
        return response, prompts[0]

    def test_answers_from_retrieved_chunks_in_order(self):
        results = [
            (Document(page_content="Empresa B {literal}"), 0.1),
            (Document(page_content="Empresa A"), 0.2),
        ]

        response, prompt = self.ask(results, "Qual o faturamento?")

        self.assertEqual(response, "resposta da LLM")
        self.assertEqual(
            prompt,
            search.PROMPT_TEMPLATE.replace(
                "{contexto}", "Empresa B {literal}\n\nEmpresa A"
            ).replace("{pergunta}", "Qual o faturamento?"),
        )

    def test_calls_llm_with_empty_context_when_nothing_is_found(self):
        _, prompt = self.ask([], "Qual o faturamento?")

        self.assertEqual(
            prompt,
            search.PROMPT_TEMPLATE.replace("{contexto}", "").replace(
                "{pergunta}", "Qual o faturamento?"
            ),
        )

    def test_reports_missing_variables(self):
        output = self.failed_start({"OPENAI_API_KEY": "secret-key"})

        for name in ENVIRONMENT.keys() - {"OPENAI_API_KEY"}:
            self.assertIn(name, output)
        self.assertNotIn("PDF_PATH", output)

    def test_reports_unavailable_database_without_secrets(self):
        output = self.failed_start(ENVIRONMENT)

        self.assertIn("banco de dados", output)
        self.assertIn("127.0.0.1", output)
        self.assertNotIn("secret", output)

    def failed_start(self, environment):
        stdout = io.StringIO()
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("config.load_dotenv"),
            redirect_stdout(stdout),
        ):
            self.assertIsNone(search.search_prompt())
        return stdout.getvalue()


if __name__ == "__main__":
    unittest.main()
