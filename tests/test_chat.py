import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, call, patch

import context
import chat


class ChatTest(unittest.TestCase):
    def run_chat(self, inputs, chain):
        stdout = io.StringIO()
        with (
            patch.object(chat, "search_prompt", return_value=chain),
            patch("builtins.input", side_effect=inputs),
            redirect_stdout(stdout),
        ):
            chat.main()
        return stdout.getvalue()

    def test_answers_questions_until_exit(self):
        chain = MagicMock()
        chain.invoke.side_effect = ["primeira", "segunda"]

        output = self.run_chat(["Pergunta 1", "   ", "Pergunta 2", "SAIR"], chain)

        self.assertEqual(
            chain.invoke.call_args_list, [call("Pergunta 1"), call("Pergunta 2")]
        )
        self.assertEqual(output.count("RESPOSTA:"), 2)
        self.assertIn("RESPOSTA: primeira", output)
        self.assertIn("RESPOSTA: segunda", output)

    def test_end_of_input_and_interrupt_close_the_chat(self):
        for signal in (EOFError, KeyboardInterrupt):
            with self.subTest(signal=signal.__name__):
                chain = MagicMock()
                self.run_chat([signal], chain)
                chain.invoke.assert_not_called()

    def test_interrupt_while_answering_closes_the_chat(self):
        chain = MagicMock()
        chain.invoke.side_effect = KeyboardInterrupt

        self.assertNotIn("RESPOSTA:", self.run_chat(["Pergunta"], chain))

    def test_interrupt_while_starting_closes_the_chat(self):
        with (
            patch.object(chat, "search_prompt", side_effect=KeyboardInterrupt),
            redirect_stdout(io.StringIO()),
        ):
            chat.main()

    def test_reports_failed_start(self):
        self.assertIn("Não foi possível iniciar o chat", self.run_chat([], None))


if __name__ == "__main__":
    unittest.main()
