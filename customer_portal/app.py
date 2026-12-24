
"""Customer-facing support portal."""

import os
import requests
import streamlit as st
from email_validator import validate_email, EmailNotValidError

API_BASE_URL = os.getenv("API_BASE_URL","http://127.0.0.1:8000",).rstrip("/")
st.set_page_config(
    page_title="Customer Support Portal",
    page_icon="🎧",
    layout="wide",
)

# ---------------------------------------------------------
# API HELPER
# ---------------------------------------------------------

def api_request(method, endpoint, **kwargs):
    """Send a request to the FastAPI backend."""
    
    try:
        headers=kwargs.pop("headers",{})
        token=st.session_state.get("access_token")
        if token:
            headers["Authorization"]=f"Bearer {token}"

        response = requests.request(
            method,
            f"{API_BASE_URL}{endpoint}",
            timeout=30,
            headers=headers,
            **kwargs,
        )

        response.raise_for_status()

        if not response.content:
            return {}

        return response.json()

    except requests.exceptions.HTTPError:
        try:
            detail = response.json().get(
                "detail",
                response.text,
            )
        except ValueError:
            detail = response.text

        st.error(f"API error: {detail}")

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the backend. "
            "Please start your FastAPI server."
        )

    except requests.exceptions.Timeout:
        st.error("The server took too long to respond.")

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

    return None

def login_customer():
    """Display the customer login form."""
    st.subheader("Customer Login")
    with st.form("customer_login"):
        email = st.text_input("Email address")
        password = st.text_input(
            "Password",
            type="password",
        )

        submitted = st.form_submit_button(
            "Sign In",
            width="stretch",
        )

        if submitted:
            if not email.strip() or not password:
                st.warning("Please enter your email and password.")
                return

            result = api_request(
                "POST",
                "/customers/login",
                json={
                    "email": email.strip().lower(),
                    "password": password,
                },
            )

            if result:
                st.session_state["access_token"] = (result["access_token"])
                st.session_state["customer"] = (result["customer"] )

                st.success("Login successful!")
                st.rerun()

# ---------------------------------------------------------
# CUSTOMER REGISTRATION
# ---------------------------------------------------------

def register_customer():
    """Display customer registration form."""

    st.subheader("Create your customer account")
    with st.form("customer_registration"):

        name = st.text_input("Full name")
        email = st.text_input("Email address")
        phone = st.text_input("Phone number (optional)")
        password=st.text_input("Create Password", type="password")
        confirm_password=st.text_input("Confirm Password",type="password")
        submitted = st.form_submit_button(
            "Register",
            width="stretch",
        )

        if submitted:

            if not name.strip():
                st.warning("Please enter your full name.")
                return

            if not email.strip():
                st.warning("Please enter your email address.")
                return

            if len(password) < 8:
                st.warning("Password must contain at least 8 characters.")
                return

            if password != confirm_password:
                st.warning("Passwords do not match.")
                return
            try:
                validated_email = validate_email(
                    email.strip(),
                    check_deliverability=False,
                )

                clean_email = validated_email.normalized.lower()

            except EmailNotValidError:
                st.error("Please enter a valid email address.")
                return

            customer = api_request(
                "POST",
                "/customers/",
                json={
                    "name": name.strip(),
                    "email": clean_email,
                    "phone": phone.strip() or None,
                    "password":password
                },
            )

            if customer:
            # Automatically log in after successful registration.
                login_result = api_request(
                    "POST",
                    "/customers/login",
                    json={
                        "email": clean_email,
                        "password": password,
                    },
                )

                if login_result:
                    st.session_state["access_token"] = (
                        login_result["access_token"]
                    )

                    st.session_state["customer"] = (
                        login_result["customer"]
                    )

                    st.success("Registration and login successful!")
                    st.rerun()

    # ---------------------------------------------------------
    # TICKET SUBMISSION
    # ---------------------------------------------------------

def show_ticket_submission(customer):
    """Allow customers to submit a support ticket."""

    st.subheader("Submit a support ticket")

    with st.form("ticket_submission"):

        subject = st.text_input(
            "Ticket subject",
            placeholder="Example: Unable to access my account",
        )

        description = st.text_area(
            "Describe your issue",
            placeholder="Explain your problem in detail...",
            height=160,
        )

        submitted = st.form_submit_button(
            "Submit Ticket",
            width="stretch",
        )

        if submitted:

            if len(subject.strip()) < 3:
                st.warning(
                    "Subject must contain at least 3 characters."
                )
                return

            if len(description.strip()) < 5:
                st.warning(
                    "Please provide more details about your issue."
                )
                return

            ticket = api_request(
                "POST",
                "/tickets/",
                json={
                    "subject": subject.strip(),
                    "description": description.strip(),
                },
            )

            if ticket:
                st.success(
                    f"Ticket submitted successfully! "
                    f"Your ticket ID is #{ticket['id']}."
                )

                st.session_state["last_submitted_ticket"] = ticket["id"]


# ---------------------------------------------------------
# CUSTOMER-AGENT CONVERSATION
# ---------------------------------------------------------

def show_ticket_conversation(ticket, customer):
    """Display and manage messages for a customer's ticket."""

    ticket_id = ticket["id"]

    st.markdown("#### 💬 Conversation with Support")

    interactions = api_request(
        "GET",
        f"/tickets/{ticket_id}/interactions",
    )

    if interactions is None:
        return

    if not interactions:
        st.info(
            "No messages yet. You can send a message "
            "to the support team below."
        )

    else:
        for interaction in interactions:

            sender_type = str(
                interaction.get("sender_type", "unknown")
            ).lower()

            message = interaction.get("message", "")
            created_at = interaction.get("created_at", "")

            if sender_type == "customer":
                with st.chat_message("user"):
                    st.markdown("**You**")
                    st.write(message)
                    st.caption(created_at)

            elif sender_type == "agent":
                with st.chat_message("assistant"):
                    st.markdown("**Support Agent**")
                    st.write(message)
                    st.caption(created_at)

            else:
                with st.chat_message("assistant"):
                    st.markdown("**Support Message**")
                    st.write(message)
                    st.caption(created_at)

    st.divider()

    st.markdown("#### Send a Message")

    with st.form(
        key=f"customer_message_form_{ticket_id}"
    ):

        message = st.text_area(
            "Your message",
            placeholder="Write your message to the support team...",
            height=100,
            key=f"customer_message_{ticket_id}",
        )

        submitted = st.form_submit_button(
            "Send Message",
            type="primary",
            width="stretch",
        )

        if submitted:

            if not message.strip():
                st.warning("Please enter a message.")
                return

            result = api_request(
                "POST",
                f"/tickets/{ticket_id}/interactions",
                json={
                    "sender_type": "customer",
                    "message": message.strip(),
                },
            )

            if result:
                st.success("Your message was sent successfully!")
                st.rerun()


# ---------------------------------------------------------
# CUSTOMER TICKETS
# ---------------------------------------------------------

def show_customer_tickets(customer):
    """Display tickets belonging to the current customer."""

    st.subheader("My support tickets")

    tickets = api_request(
        "GET",
        f"/customers/{customer['id']}/tickets",
    )

    if tickets is None:
        return

    if not tickets:
        st.info(
            "You haven't submitted any support tickets yet."
        )
        return

    for ticket in tickets:

        with st.expander(
            f"Ticket #{ticket['id']} — {ticket['subject']}",
            expanded=(
                st.session_state.get("last_submitted_ticket")
                == ticket["id"]
            ),
        ):

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Status",
                ticket["status"].replace("_", " ").title(),
            )

            col2.metric(
                "Priority",
                ticket["priority"] or "Not assigned",
            )

            col3.metric(
                "Category",
                ticket["category"] or "Not classified",
            )

            st.markdown("**Description**")
            st.write(ticket["description"])

            st.caption(
                f"Created: {ticket['created_at']}"
            )

            st.divider()

            show_ticket_conversation(
                ticket,
                customer,
            )


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------

def main():
    """Run the customer support portal."""

    customer = st.session_state.get("customer")
    if customer is None:    
        st.title("🎧 Customer Support Portal")
        st.write(
            "Submit support requests, communicate with support agents "
            "and track your ticket progress."
        )
        login_tab,register_tab=st.tabs(["Login","Create Account"])

        with login_tab:
            login_customer()

        with register_tab:
            register_customer()
        return

    with st.sidebar:
        st.header("Customer Account")
        st.write(f"**Name:** {customer['name']}")
        st.write(f"**Email:** {customer['email']}")
        st.write(f"**Customer ID:** {customer['id']}")

        st.divider()

        if st.button("Sign out",width="stretch",):
            st.session_state.pop("customer", None)
            st.session_state.pop("access_token",None)
            st.rerun()

    tab1, tab2 = st.tabs(
        [
            "Submit a Ticket",
            "My Tickets & Messages",
        ]
    )

    with tab1:
        show_ticket_submission(customer)

    with tab2:
        show_customer_tickets(customer)

if __name__ == "__main__":
    main()
