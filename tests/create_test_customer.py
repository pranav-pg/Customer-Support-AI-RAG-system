
"""Create a customer for ticket API testing."""

from src.database import SessionLocal, Base, engine
from src.models import Customer

Base.metadata.create_all(bind=engine)

db = SessionLocal()

try:
    customer = db.query(Customer).filter_by(
        email="test@example.com"
    ).first()

    if customer is None:
        customer = Customer(
            name="Test Customer",
            email="test@example.com",
            phone="9876543210",
        )
        db.add(customer)
        db.commit()
        db.refresh(customer)

    print("Customer ID:", customer.id)

finally:
    db.close()
