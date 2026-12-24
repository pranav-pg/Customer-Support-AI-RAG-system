
"""API endpoints for customer management."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from src.database import get_db
from src.auth import hash_password, verify_password, create_access_token,get_current_customer
from src.models import Customer, Ticket
from src.api.schemas import(
    CustomerCreate,
    CustomerResponse,
    TicketResponse,
    CustomerLogin, 
    CustomerTokenResponse)

router = APIRouter(
    prefix="/customers",
    tags=["Customers"],
)


@router.post("/",response_model=CustomerResponse,status_code=status.HTTP_201_CREATED,)
def create_customer(customer_data: CustomerCreate,db: Session = Depends(get_db),):
    """Register a new customer."""
    existing_customer = db.scalar(
        select(Customer).where(
            Customer.email == customer_data.email
        )
    )

    if existing_customer:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
            detail="A customer with this email already exists.",
        )

    customer = Customer(
        name=customer_data.name,
        email=str(customer_data.email).lower(),
        phone=customer_data.phone,
        password_hash=hash_password(customer_data.password)
    )

    try:
        db.add(customer)
        db.commit()
        db.refresh(customer)
        return customer

    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Customer email already exists.",
        ) from error

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to create customer.",
        ) from error


@router.get("/",response_model=list[CustomerResponse],)
def get_customers(db: Session = Depends(get_db)):
    """Retrieve registered customers."""

    statement = select(Customer).order_by(Customer.id.desc())
    return db.scalars(statement).all()

@router.post("/login",response_model=CustomerTokenResponse)
def login_customer(login_data: CustomerLogin,db: Session = Depends(get_db),):
    """Authenticate a customer and return a JWT."""    
    
    email=str(login_data.email).lower()
    customer = db.scalar(
        select(Customer).where(
            Customer.email == email
        )
    )

    if ( customer is None
        or customer.password_hash is None
        or not verify_password(login_data.password,customer.password_hash,)
    ):
        raise HTTPException(status_code=401,detail="Invalid email or password.",)

    token = create_access_token(customer.id)

    return {
        "access_token": token,
        "token_type": "bearer",
        "customer":customer
    }
    
@router.get("/{customer_id}",response_model=CustomerResponse,)
def get_customer(customer_id: int,db: Session = Depends(get_db),):
    """Retrieve a customer using their ID."""
    customer = db.get(Customer, customer_id)

    if customer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer not found.",
        )

    return customer


@router.get("/{customer_id}/tickets",response_model=list[TicketResponse],)
def get_customer_tickets(customer_id: int,db: Session = Depends(get_db),current_customer:Customer=Depends(get_current_customer)):
    """Retrieve tickets belonging to ths authenticated customer."""
 
    if customer_id != current_customer.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to view these tickests",
        )

    statement = (
        select(Ticket)
        .where(Ticket.customer_id == current_customer.id)
        .order_by(Ticket.created_at.desc())
    )

    return db.scalars(statement).all()