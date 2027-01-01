from unittest.mock import Mock

import pytest

from app.services.retrieval import search


@pytest.mark.parametrize("field", ["top_k", "candidates"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_limits_do_not_query_database(field, value):
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = []
    with pytest.raises(ValueError, match=field):
        search(conn, "example", **{field: value})
    conn.execute.assert_not_called()


@pytest.fixture(scope="module", autouse=True)
def _db_and_samples():
    """Limit validation uses a mock connection and needs no database fixtures."""
