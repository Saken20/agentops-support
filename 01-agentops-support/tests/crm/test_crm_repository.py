"""CRMRepository against a seeded per-test SQLite DB (``crm_repo`` fixture)."""

from __future__ import annotations

import asyncio
import datetime as dt

import pytest

from agentops.core.domain import (
    Application,
    ApplicationStatus,
    Participant,
    PaymentStatus,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)
from agentops.core.errors import ToolError
from agentops.core.tools import (
    BookSlotArgs,
    CreatePaymentArgs,
    CreateTicketArgs,
    DeleteApplicationArgs,
    split_tool_error,
)
from agentops.crm import CRMRepository


def _code(exc: pytest.ExceptionInfo[ToolError]) -> str:
    return split_tool_error(str(exc.value))[0]


# ----------------------------------------------------------------------------- reads


async def test_get_application_returns_domain_model(crm_repo: CRMRepository) -> None:
    app = await crm_repo.get_application("APP-000002")
    assert isinstance(app, Application)
    assert app.status is ApplicationStatus.NEEDS_INFO
    assert app.status_comment == "missing charter"
    # SQLite drops tzinfo; the repository must hand back aware UTC datetimes
    assert app.created_at.tzinfo is not None
    assert app.created_at == dt.datetime(2026, 11, 1, 9, 0, tzinfo=dt.UTC)


async def test_get_application_missing(crm_repo: CRMRepository) -> None:
    assert await crm_repo.get_application("APP-999999") is None


async def test_latest_application_picks_newest(crm_repo: CRMRepository) -> None:
    # both PRT-00002 applications share created_at: ties break on the higher id
    app = await crm_repo.latest_application("PRT-00002")
    assert app is not None and app.id == "APP-000003"
    assert await crm_repo.latest_application("PRT-09999") is None


async def test_get_participant(crm_repo: CRMRepository) -> None:
    p = await crm_repo.get_participant("PRT-00001")
    assert isinstance(p, Participant)
    assert p.telegram_id == 1001
    assert await crm_repo.get_participant("PRT-09999") is None
    assert await crm_repo.count_participants() == 2


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("qazaq", ["PRT-00001"]),  # company, case-insensitive
        ("STEPPE ai", ["PRT-00002"]),
        ("айгерим", ["PRT-00001"]),  # Cyrillic case folding (SQLite lower() override)
        ("САПАРОВА", ["PRT-00001"]),
        ("IVAN@example.com", ["PRT-00002"]),  # full email, case-insensitive
        ("900101400013", ["PRT-00001"]),  # IIN
        ("190440023456", ["PRT-00002"]),  # BIN
        ("+7 701 123 45 67", ["PRT-00001"]),  # phone with separators
        ("8 (777) 987-65-43", ["PRT-00002"]),  # local 8-prefix phone
        ("7011234567", ["PRT-00001"]),  # local 10-digit mobile
        # identifiers match only exactly: partial digits / emails are not an oracle
        ("ivan@example", []),
        ("example", []),
        ("9001014", []),
        ("701123", []),
        ("tg:1001", ["PRT-00001"]),  # exact telegram id
        ("tg:1", []),  # ...not a substring match
        ("nobody-here", []),
        ("   ", []),
    ],
)
async def test_search_participants(
    crm_repo: CRMRepository, query: str, expected: list[str]
) -> None:
    found = await crm_repo.search_participants(query)
    assert [p.id for p in found] == expected


async def test_search_escapes_like_wildcards(crm_repo: CRMRepository) -> None:
    assert await crm_repo.search_participants("%") == []
    assert await crm_repo.search_participants("_") == []


async def test_search_respects_limit(crm_repo: CRMRepository) -> None:
    assert len(await crm_repo.search_participants("a", limit=1)) == 1


async def test_search_companies_is_company_only(crm_repo: CRMRepository) -> None:
    assert await crm_repo.search_companies("qazaq") == ["Qazaq Robotics"]
    assert await crm_repo.search_companies("айгерим") == []  # person names are not searched
    assert await crm_repo.search_companies("  ") == []


async def test_get_payments_by_each_key(crm_repo: CRMRepository) -> None:
    by_id = await crm_repo.get_payments(payment_id="PAY-000001")
    assert [p.id for p in by_id] == ["PAY-000001"]
    assert by_id[0].status is PaymentStatus.PAID

    by_app = await crm_repo.get_payments(application_id="APP-000001")
    assert [p.id for p in by_app] == ["PAY-000002"]

    # participant -> latest application (APP-000003) -> its payments
    by_participant = await crm_repo.get_payments(participant_id="PRT-00002")
    assert [p.id for p in by_participant] == ["PAY-000001"]


async def test_get_payments_empty_and_invalid(crm_repo: CRMRepository) -> None:
    assert await crm_repo.get_payments(application_id="APP-000002") == []
    assert await crm_repo.get_payments(payment_id="PAY-999999") == []
    assert await crm_repo.get_payments(participant_id="PRT-09999") == []
    with pytest.raises(ToolError) as exc:
        await crm_repo.get_payments()
    assert _code(exc) == "invalid_args"


async def test_list_free_slots_filters_and_orders(crm_repo: CRMRepository) -> None:
    free = await crm_repo.list_free_slots()
    assert [s.id for s in free] == ["SLOT-0001", "SLOT-0003"]
    assert all(s.is_free for s in free)

    later = await crm_repo.list_free_slots(date_from=dt.date(2026, 12, 22))
    assert [s.id for s in later] == ["SLOT-0003"]
    earlier = await crm_repo.list_free_slots(date_to=dt.date(2026, 12, 21))
    assert [s.id for s in earlier] == ["SLOT-0001"]
    assert len(await crm_repo.list_free_slots(limit=1)) == 1


# ----------------------------------------------------------------------------- book_slot


async def test_book_slot_by_id(crm_repo: CRMRepository) -> None:
    slot = await crm_repo.book_slot(
        BookSlotArgs(participant_id="PRT-00001", slot_id="SLOT-0001", topic="residency")
    )
    assert slot.participant_id == "PRT-00001"
    assert slot.topic == "residency"
    assert [s.id for s in await crm_repo.list_free_slots()] == ["SLOT-0003"]


async def test_book_slot_is_idempotent_for_same_participant(crm_repo: CRMRepository) -> None:
    args = BookSlotArgs(participant_id="PRT-00001", slot_id="SLOT-0001")
    first = await crm_repo.book_slot(args)
    again = await crm_repo.book_slot(args)
    assert first == again


async def test_book_slot_taken_by_other_is_conflict(crm_repo: CRMRepository) -> None:
    with pytest.raises(ToolError) as exc:
        await crm_repo.book_slot(BookSlotArgs(participant_id="PRT-00001", slot_id="SLOT-0002"))
    assert _code(exc) == "conflict"


async def test_book_slot_unknown_slot_or_participant(crm_repo: CRMRepository) -> None:
    with pytest.raises(ToolError) as exc:
        await crm_repo.book_slot(BookSlotArgs(participant_id="PRT-00001", slot_id="SLOT-9999"))
    assert _code(exc) == "not_found"
    with pytest.raises(ToolError) as exc:
        await crm_repo.book_slot(BookSlotArgs(participant_id="PRT-09999", slot_id="SLOT-0001"))
    assert _code(exc) == "not_found"


async def test_book_slot_by_date_and_time(crm_repo: CRMRepository) -> None:
    by_date = await crm_repo.book_slot(
        BookSlotArgs(participant_id="PRT-00001", date=dt.date(2026, 12, 21))
    )
    assert by_date.id == "SLOT-0001"  # 11:00 is already taken, so first free is 10:00

    by_time = await crm_repo.book_slot(
        BookSlotArgs(participant_id="PRT-00002", date=dt.date(2026, 12, 22), time=dt.time(15, 0))
    )
    assert by_time.id == "SLOT-0003"


async def test_book_slot_by_date_without_free_slot(crm_repo: CRMRepository) -> None:
    with pytest.raises(ToolError) as exc:
        await crm_repo.book_slot(
            BookSlotArgs(
                participant_id="PRT-00001", date=dt.date(2026, 12, 21), time=dt.time(11, 0)
            )
        )
    assert _code(exc) == "conflict"
    assert "2026-12-21 11:00" in str(exc.value)
    with pytest.raises(ToolError) as exc:
        await crm_repo.book_slot(BookSlotArgs(participant_id="PRT-00001", date=dt.date(2027, 1, 1)))
    assert _code(exc) == "conflict"


async def test_concurrent_booking_has_single_winner(crm_repo: CRMRepository) -> None:
    results = await asyncio.gather(
        crm_repo.book_slot(BookSlotArgs(participant_id="PRT-00001", slot_id="SLOT-0003")),
        crm_repo.book_slot(BookSlotArgs(participant_id="PRT-00002", slot_id="SLOT-0003")),
        return_exceptions=True,
    )
    winners = [r for r in results if not isinstance(r, BaseException)]
    losers = [r for r in results if isinstance(r, ToolError)]
    assert len(winners) == 1 and len(losers) == 1
    assert split_tool_error(str(losers[0]))[0] == "conflict"


# ----------------------------------------------------------------------------- tickets


async def test_create_ticket_allocates_sequential_ids(crm_repo: CRMRepository) -> None:
    t1 = await crm_repo.create_ticket(
        CreateTicketArgs(
            subject="Need an invoice",
            description="Please send the invoice for APP-000001",
            category=TicketCategory.PAYMENT,
            priority=TicketPriority.HIGH,
            participant_id="PRT-00001",
            conversation_id="web:abc",
        )
    )
    t2 = await crm_repo.create_ticket(CreateTicketArgs(subject="Hello", description="anonymous"))
    assert (t1.id, t2.id) == ("TCK-000001", "TCK-000002")
    assert t1.status is TicketStatus.OPEN
    assert t1.category is TicketCategory.PAYMENT and t1.priority is TicketPriority.HIGH
    assert t1.conversation_id == "web:abc"
    assert t2.participant_id is None and t2.category is TicketCategory.QUESTION
    assert t1.created_at.tzinfo is not None


async def test_create_ticket_concurrently_gets_unique_ids(crm_repo: CRMRepository) -> None:
    tickets = await asyncio.gather(
        *(
            crm_repo.create_ticket(CreateTicketArgs(subject=f"subject {i}", description="text"))
            for i in range(4)
        )
    )
    assert len({t.id for t in tickets}) == 4


async def test_create_ticket_unknown_participant(crm_repo: CRMRepository) -> None:
    with pytest.raises(ToolError) as exc:
        await crm_repo.create_ticket(
            CreateTicketArgs(subject="Hi there", description="text", participant_id="PRT-09999")
        )
    assert _code(exc) == "not_found"


# ----------------------------------------------------------------------------- dangerous


async def test_create_payment_pending_with_next_id(crm_repo: CRMRepository) -> None:
    payment = await crm_repo.create_payment(
        CreatePaymentArgs(application_id="APP-000002", amount_kzt=25000)
    )
    assert payment.id == "PAY-000003"
    assert payment.status is PaymentStatus.PENDING
    assert payment.paid_at is None
    assert [p.id for p in await crm_repo.get_payments(application_id="APP-000002")] == [
        "PAY-000003"
    ]


async def test_create_payment_errors(crm_repo: CRMRepository) -> None:
    with pytest.raises(ToolError) as exc:
        await crm_repo.create_payment(CreatePaymentArgs(application_id="APP-999999", amount_kzt=1))
    assert _code(exc) == "not_found"

    await crm_repo.delete_application(DeleteApplicationArgs(application_id="APP-000001"))
    with pytest.raises(ToolError) as exc:
        await crm_repo.create_payment(CreatePaymentArgs(application_id="APP-000001", amount_kzt=1))
    assert _code(exc) == "conflict"


async def test_delete_application_is_soft_and_idempotent(crm_repo: CRMRepository) -> None:
    before = await crm_repo.get_application("APP-000001")
    assert before is not None
    app = await crm_repo.delete_application(
        DeleteApplicationArgs(application_id="APP-000001", reason="duplicate")
    )
    assert app.status is ApplicationStatus.WITHDRAWN
    assert app.status_comment == "duplicate"
    assert app.updated_at > before.updated_at

    again = await crm_repo.delete_application(DeleteApplicationArgs(application_id="APP-000001"))
    assert again == app  # no second update
    stored = await crm_repo.get_application("APP-000001")
    assert stored is not None and stored.status is ApplicationStatus.WITHDRAWN


async def test_delete_application_missing(crm_repo: CRMRepository) -> None:
    with pytest.raises(ToolError) as exc:
        await crm_repo.delete_application(DeleteApplicationArgs(application_id="APP-999999"))
    assert _code(exc) == "not_found"
