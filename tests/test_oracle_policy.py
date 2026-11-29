import pytest

from keyhole import air
from keyhole.checker import check_endpoints
from keyhole.policy import Policy, PolicyError, parse_rule


@pytest.mark.parametrize("guard", [
    air.member("admin", air.principal("uid"), air.const("role")),
    air.eq(air.principal("is_superuser"), air.const(True)),
])
def test_global_grants_decided_by_core(guard):
    rule = parse_rule('member(admin, "role") or principal.is_superuser', "uid")
    policy = Policy(rules={("Role", "update"): rule}, confirmed={"Role": True})
    ep = air.Endpoint("PATCH", "/role", "app.py", 1)
    ep.effects.append(air.Effect("update", "Role", True, [guard]))
    assert check_endpoints([ep], policy)[0].verdict == "safe"
    ep.effects[0].guards = [air.member("admin", air.principal("uid"), air.fld("role"))]
    assert check_endpoints([ep], policy)[0].verdict == "violation"


def test_member_relation_must_be_identifier():
    with pytest.raises(PolicyError):
        parse_rule('member(a.b, "role")')
