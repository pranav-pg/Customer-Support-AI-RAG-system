from src.database import SessionLocal
from src.ml.duplicate_detector import find_similar_tickets, find_similar_resolved_tickets


def test_duplicate_ticket_detection():
    db = SessionLocal()

    try:
        results = find_similar_tickets(
            subject="Refund not received",
            description=(
                "I requested a refund five days ago, "
                "but I have not received the money."
            ),
            db=db,
            threshold=0.70,
        )

        for result in results:
            print(result)

        assert len(results) >= 2

        ticket_ids = [item["ticket_id"] for item in results]

        assert 1 in ticket_ids
        assert 2 in ticket_ids

    finally:
        db.close()

def test_similar_resolved_ticket_detection():
    db = SessionLocal()

    try:
        results = find_similar_resolved_tickets(
            subject="Refund request inquiry",
            description="How can I get my refund?",
            db=db,
            exclude_ticket_id=3,
            threshold=0.30,
        )

        for result in results:
            print(result)

        assert all(
            result["status"] == "resolved"
            for result in results
        )

        assert any(
            result["ticket_id"] == 1
            for result in results
        )

    finally:
        db.close()


if __name__ == "__main__":
    test_duplicate_ticket_detection()
    test_similar_resolved_ticket_detection()
    print("All duplicate detection tests passed.")