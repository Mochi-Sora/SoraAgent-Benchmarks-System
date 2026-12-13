import unittest

import models
from invoice import invoice_title
from models import display_name


class InvoiceTests(unittest.TestCase):
    def test_title(self):
        self.assertEqual(invoice_title({"name": "Ada"}), "Ada invoice")

    def test_display_name(self):
        self.assertEqual(display_name({"name": "Ada"}), "Ada")

    def test_deprecated_alias_removed(self):
        self.assertFalse(hasattr(models, "customer_name"))


if __name__ == "__main__":
    unittest.main()
