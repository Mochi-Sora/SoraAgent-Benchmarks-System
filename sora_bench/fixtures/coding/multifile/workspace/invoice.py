"""Invoice rendering helpers."""

from models import customer_name


def invoice_title(customer):
    return customer_name(customer) + " invoice"
