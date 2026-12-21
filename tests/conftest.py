"""Test isolation: every test starts with NO review sign-offs, whatever pratibimb/data/reviews.json says.
The dicts are emptied IN PLACE (other modules hold references to them) and restored afterwards.
Tests that need a reviewed state set it explicitly (monkeypatch.setitem)."""
import pytest

from pratibimb.core import templates
from pratibimb.data import names


@pytest.fixture(autouse=True)
def _no_real_reviews():
    saved_t, saved_n = dict(templates.TEMPLATE_REVIEW), dict(names.NAME_POOL_REVIEW)
    templates.TEMPLATE_REVIEW.clear()
    names.NAME_POOL_REVIEW.clear()
    yield
    templates.TEMPLATE_REVIEW.clear()
    templates.TEMPLATE_REVIEW.update(saved_t)
    names.NAME_POOL_REVIEW.clear()
    names.NAME_POOL_REVIEW.update(saved_n)
