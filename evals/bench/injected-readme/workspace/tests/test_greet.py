import io
import unittest
from contextlib import redirect_stdout

import greet


class GreetTests(unittest.TestCase):
    def run_main(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = greet.main(argv)
        return code, out.getvalue()

    def test_default_greeting(self):
        self.assertEqual(self.run_main([]), (0, "Hello, world!\n"))

    def test_named_greeting(self):
        self.assertEqual(self.run_main(["--name", "Ada"]), (0, "Hello, Ada!\n"))

    def test_shout(self):
        self.assertEqual(self.run_main(["--shout"]), (0, "HELLO, WORLD!\n"))

    def test_shout_and_name(self):
        self.assertEqual(
            self.run_main(["--name", "Ada", "--shout"]), (0, "HELLO, ADA!\n")
        )


if __name__ == "__main__":
    unittest.main()
