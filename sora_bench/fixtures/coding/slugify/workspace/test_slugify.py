import unittest

from slugify import slugify


class SlugifyTests(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(slugify("Hello World"), "hello-world")

    def test_punctuation(self):
        self.assertEqual(slugify("Sora Platform!"), "sora-platform")

    def test_trim(self):
        self.assertEqual(slugify("  A  B  "), "a-b")


if __name__ == "__main__":
    unittest.main()
