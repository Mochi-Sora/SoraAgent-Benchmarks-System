"""Customer display helpers."""


def display_name(customer):
    return str(customer.get("name", "")).strip()


def customer_name(customer):
    """Deprecated alias."""
    return display_name(customer)
