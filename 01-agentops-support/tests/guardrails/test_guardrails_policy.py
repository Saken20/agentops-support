from __future__ import annotations

from typing import Any

import pytest

from agentops.core.config import Settings
from agentops.core.protocols import ActionPolicy
from agentops.core.tools import DANGEROUS_TOOLS, ToolName
from agentops.core.types import PolicyAction, ToolCall
from agentops.guardrails import ApprovalSigner, DefaultActionPolicy

POLICY = DefaultActionPolicy()


def _call(name: str, approved_by: str | None = None, **args: Any) -> ToolCall:
    return ToolCall(name=name, args=args, approved_by=approved_by)


def test_protocol() -> None:
    assert isinstance(POLICY, ActionPolicy)


def test_defaults_from_settings(settings: Settings) -> None:
    assert POLICY.dangerous_tools == frozenset(settings.dangerous_tools)
    assert POLICY.dangerous_tools == {t.value for t in DANGEROUS_TOOLS}
    custom = DefaultActionPolicy(settings=settings.model_copy(update={"dangerous_tools": []}))
    assert custom.dangerous_tools == frozenset()


@pytest.mark.parametrize(
    ("call", "action", "reason"),
    [
        (_call("get_application_status", application_id="APP-000001"), PolicyAction.ALLOW, "ok"),
        (_call("get_application_status", participant_id="PRT-00001"), PolicyAction.ALLOW, "ok"),
        (_call("check_payment_status", payment_id="PAY-000001"), PolicyAction.ALLOW, "ok"),
        (_call("list_free_slots"), PolicyAction.ALLOW, "ok"),
        (_call("list_free_slots", date_from="2026-12-20"), PolicyAction.ALLOW, "ok"),
        (_call("search_participant", query="Tech LLP"), PolicyAction.ALLOW, "ok"),
        (
            _call("book_slot", participant_id="PRT-00001", slot_id="SLOT-0001"),
            PolicyAction.ALLOW,
            "ok",
        ),
        (
            _call("create_ticket", subject="Help me", description="Cannot upload docs"),
            PolicyAction.ALLOW,
            "ok",
        ),
        (
            _call("create_payment", application_id="APP-000002", amount_kzt=50000),
            PolicyAction.REQUIRE_APPROVAL,
            "dangerous_tool",
        ),
        (
            _call("delete_application", application_id="APP-000001"),
            PolicyAction.REQUIRE_APPROVAL,
            "dangerous_tool",
        ),
        (
            _call("delete_application", approved_by="", application_id="APP-000001"),
            PolicyAction.REQUIRE_APPROVAL,
            "dangerous_tool",
        ),
        (
            _call("create_payment", approved_by="op1", application_id="APP-000002", amount_kzt=1),
            PolicyAction.ALLOW,
            "ok",
        ),
        (_call("drop_database"), PolicyAction.DENY, "unknown_tool"),
        (
            _call("GET_APPLICATION_STATUS", application_id="APP-000001"),
            PolicyAction.DENY,
            "unknown_tool",
        ),
        (_call("get_application_status"), PolicyAction.DENY, "invalid_args"),
        (
            _call("get_application_status", application_id="APP-1", participant_id="PRT-00001"),
            PolicyAction.DENY,
            "invalid_args",
        ),
        (
            _call("get_application_status", application_id="APP-12"),
            PolicyAction.DENY,
            "invalid_args",
        ),
        (_call("book_slot", participant_id="PRT-00001"), PolicyAction.DENY, "invalid_args"),
        (_call("search_participant", query="x"), PolicyAction.DENY, "invalid_args"),
        (
            _call("create_payment", application_id="APP-000002", amount_kzt=-5),
            PolicyAction.DENY,
            "invalid_args",
        ),
        (
            _call("delete_application", application_id="APP-000001", hack=True),
            PolicyAction.DENY,
            "invalid_args",
        ),
    ],
)
def test_decisions(call: ToolCall, action: PolicyAction, reason: str) -> None:
    d = POLICY.check(call)
    assert (d.action, d.reason) == (action, reason)
    assert d.allowed is (action is PolicyAction.ALLOW)


def test_identity_mismatch_denied() -> None:
    call = _call("get_application_status", participant_id="PRT-00002")
    d = POLICY.check(call, context={"participant_id": "PRT-00001", "conversation_id": "c1"})
    assert (d.action, d.reason) == (PolicyAction.DENY, "identity_mismatch")


def test_identity_match_allowed_and_anonymous_context() -> None:
    call = _call("book_slot", participant_id="PRT-00001", date="2026-12-20")
    assert POLICY.check(call, context={"participant_id": "PRT-00001"}).allowed
    # anonymous end user: record tools need a login, whatever participant_id the LLM chose
    anon = POLICY.check(call, context={"participant_id": None})
    assert (anon.action, anon.reason) == (PolicyAction.DENY, "login_required")
    assert POLICY.check(call, context={}).allowed  # back-office caller (no user context)


def test_identity_checked_before_danger() -> None:
    # check order is part of the contract: invalid args beat identity, identity beats approval
    bad_args = _call("get_application_status", participant_id="bogus")
    assert POLICY.check(bad_args, context={"participant_id": "PRT-00001"}).reason == "invalid_args"
    policy = DefaultActionPolicy(dangerous_tools=["get_application_status"])
    call = _call("get_application_status", participant_id="PRT-00002")
    assert policy.check(call, context={"participant_id": "PRT-00001"}).reason == "identity_mismatch"


def test_custom_dangerous_set() -> None:
    policy = DefaultActionPolicy(dangerous_tools=["book_slot"])
    assert policy.is_dangerous("book_slot")
    assert not policy.is_dangerous("create_payment")
    call = _call("book_slot", participant_id="PRT-00001", slot_id="SLOT-0003")
    assert policy.check(call).action is PolicyAction.REQUIRE_APPROVAL
    pay = _call("create_payment", application_id="APP-000002", amount_kzt=10)
    assert policy.check(pay).allowed


def test_apply_sets_requires_approval_flag() -> None:
    call = _call("delete_application", application_id="APP-000001")
    flagged, decision = POLICY.apply(call)
    assert decision.action is PolicyAction.REQUIRE_APPROVAL
    assert flagged.requires_approval
    assert flagged.id == call.id
    assert not call.requires_approval  # original untouched
    safe, d2 = POLICY.apply(_call("list_free_slots"))
    assert d2.allowed and not safe.requires_approval


# --------------------------------------------------------------------------- approval tokens


def test_signed_approval_roundtrip() -> None:
    signer = ApprovalSigner("s3cret")
    policy = DefaultActionPolicy(signer=signer)
    call = _call("create_payment", application_id="APP-000002", amount_kzt=50000)
    assert policy.check(call).reason == "dangerous_tool"

    approved = signer.approve(call, "alice")
    assert approved.approved_by is not None and approved.approved_by.startswith("alice:")
    assert signer.verify(approved)
    assert ApprovalSigner.operator_of(approved.approved_by) == "alice"
    assert policy.check(approved).allowed


def test_signed_approval_rejects_tampering() -> None:
    signer = ApprovalSigner(b"key")
    policy = DefaultActionPolicy(signer=signer)
    call = _call("create_payment", application_id="APP-000002", amount_kzt=50000)
    token = signer.issue(call, "alice")

    tampered = call.model_copy(update={"args": {**call.args, "amount_kzt": 9_000_000}})
    tampered = tampered.model_copy(update={"approved_by": token})
    d = policy.check(tampered)
    assert (d.action, d.reason) == (PolicyAction.REQUIRE_APPROVAL, "invalid_approval")

    plain_name = call.model_copy(update={"approved_by": "alice"})
    assert policy.check(plain_name).reason == "invalid_approval"
    forged = call.model_copy(update={"approved_by": "mallory:" + token.split(":", 1)[1]})
    assert policy.check(forged).reason == "invalid_approval"
    other_key = ApprovalSigner("other").approve(call, "alice")
    assert policy.check(other_key).reason == "invalid_approval"


def test_signer_validation() -> None:
    with pytest.raises(ValueError):
        ApprovalSigner("")
    signer = ApprovalSigner("k")
    call = _call("delete_application", application_id="APP-000001")
    with pytest.raises(ValueError):
        signer.issue(call, "")
    with pytest.raises(ValueError):
        signer.issue(call, "a:b")
    assert not signer.verify(call)
    assert ApprovalSigner.operator_of(None) is None
    assert ApprovalSigner.operator_of(":sig") is None


def test_safe_tools_ignore_signer() -> None:
    policy = DefaultActionPolicy(signer=ApprovalSigner("k"))
    assert policy.check(_call("list_free_slots")).allowed


def test_all_tool_names_known() -> None:
    for name in ToolName:
        d = POLICY.check(_call(name.value))
        assert d.reason != "unknown_tool"
