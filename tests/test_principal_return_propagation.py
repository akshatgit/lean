"""Returned-row propagation that the principal-identity guard builds on:
`return helper(...)` returns the helper's row, a literal `return None` path does not
erase the row other paths return, and a single dispatch target binds its result.
Request-keyed reads must still never be taken for the caller."""
import pytest

from keyhole import air
from keyhole.policy import parse_policy
from keyhole.adapters import FastAPISQLAlchemyAdapter

from test_extract_principal_queries import extract

IDENTITY = air.eq(air.fld("id"), air.principal("id"))

LOOKUP = """
        def lookup(db, key):
            row = db.get(User, key)
            return row
"""


@pytest.mark.parametrize("trusted", [False, True])
def test_returned_helper_row_reaches_principal(tmp_path, trusted):
    ep = extract(tmp_path, LOOKUP + """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            return lookup(db, token)
        @app.get("/")
        def route(actor=Depends(get_current_user)):
            return actor
    """, trusted)
    read, = ep.effects
    assert read.selector == air.eq(air.fld("api_key"), air.param("token"))
    assert IDENTITY in read.guards


@pytest.mark.parametrize("trusted", [False, True])
def test_request_keyed_helper_row_is_not_the_caller(tmp_path, trusted):
    ep = extract(tmp_path, LOOKUP + """
        def get_current_user(uid: str, token=Security(header), db=Depends(get_db)):
            return lookup(db, uid)
        @app.get("/")
        def route(actor=Depends(get_current_user)):
            return actor
    """, trusted)
    read, = ep.effects
    assert read.selector == air.eq(air.fld("api_key"), air.param("uid"))
    assert IDENTITY not in read.guards


def test_literal_none_path_keeps_returned_row(tmp_path):
    ep = extract(tmp_path, LOOKUP + """
        def find(db, key):
            if not key:
                return None
            row = db.get(User, key)
            return row
        def get_current_user(token=Security(header), db=Depends(get_db)):
            user = find(db, token)
            if user is None:
                raise ValueError()
            return user
        @app.get("/")
        def route(actor=Depends(get_current_user)):
            return actor
    """)
    read, = ep.effects
    assert IDENTITY in read.guards


def test_unknown_return_path_drops_returned_row(tmp_path):
    ep = extract(tmp_path, LOOKUP + """
        def find(db, key, other):
            if other:
                return other.copy()
            row = db.get(User, key)
            return row
        def get_current_user(token=Security(header), db=Depends(get_db)):
            user = find(db, token, token)
            return user
        @app.get("/")
        def route(actor=Depends(get_current_user)):
            return actor
    """)
    read = next(e for e in ep.effects if e.resource == "User")
    assert IDENTITY not in read.guards
