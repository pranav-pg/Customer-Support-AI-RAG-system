
"""Streamlit dashboard for AI-powered customer support."""

from typing import Any
import os
import pandas as pd
import streamlit as st
from dashboard.api_client import APIClient, APIClientError
from src.logger import setup_logger


logger = setup_logger("dashboard")

st.set_page_config(
    page_title="Customer Support Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)


STATUSES = [
    "open",
    "in_progress",
    "pending",
    "resolved",
    "closed",
]


# ---------------------------------------------------------
# API AND DATA HELPERS
# ---------------------------------------------------------

def api_call(method_name: str, *args: Any, access_token:str|None=None,) -> Any:
    """Execute one API operation using the logged-in agent token."""
    token=access_token or st.session_state.get("agent_access_token")

    client = APIClient(access_token=token)
    try:
        method = getattr(client, method_name)
        return method(*args)

    finally:

        client.close()

def show_agent_login() -> None:
    """Display agent login and save the JWT token."""

    st.title("🎧 Support Agent Login")
    st.write("Log in using your support agent account.")

    with st.form("agent_login_form"):
        email = st.text_input("Agent Email")
        password = st.text_input(
            "Password",
            type="password",
        )

        submitted = st.form_submit_button(
            "Login",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not email.strip() or not password:
            st.warning("Enter your email and password.")
            return

        client = APIClient()

        try:
            result = client.post(
                "/agents/login",
                {
                    "email": email.strip(),
                    "password": password,
                },
            )

            st.session_state["agent_access_token"] = (
                result["access_token"]
            )
            st.session_state["agent"] = result["agent"]

            st.success("Login successful.")
            st.rerun()

        except APIClientError as exc:
            st.error(str(exc))

        finally:
            client.close()


def require_agent_login() -> bool:
    """Require an authenticated agent before showing the dashboard."""

    if not st.session_state.get("agent_access_token"):
        show_agent_login()
        return False

    return True


@st.cache_data(ttl=30)
def load_tickets(access_token:str) -> list[dict[str, Any]]:
    """Fetch tickets from FastAPI using the authenticated agent."""
    return api_call("get_tickets",access_token=access_token,)


def refresh_tickets() -> None:
    """Clear cached ticket data."""
    load_tickets.clear()


def make_dataframe(tickets: list[dict[str, Any]],) -> pd.DataFrame:
    """Convert API ticket data into a DataFrame."""
    if not tickets:
        return pd.DataFrame()

    return pd.DataFrame(tickets)


def normalize(value: Any) -> str:
    """Normalize values for comparisons and display."""
    if value is None:
        return "Unknown"

    return str(value).strip()


def metric_count(df: pd.DataFrame,column: str,value: str,) -> int:
    """Count records matching a column value."""
    if column not in df.columns:
        return 0

    return int(
        df[column]
        .fillna("")
        .astype(str)
        .str.lower()
        .eq(value.lower())
        .sum()
    )


def show_error(error: Exception) -> None:
    """Display an API error."""
    logger.exception("Dashboard operation failed: %s", error)
    st.error(str(error))


def display_ticket_table(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> None:
    """Display a safe subset of ticket columns."""
    if df.empty:
        st.info("No tickets available.")
        return

    if columns is None:
        columns = [
            "id",
            "subject",
            "category",
            "priority",
            "status",
            "created_at",
        ]

    available = [col for col in columns if col in df.columns]

    if not available:
        st.warning("The ticket API returned no displayable fields.")
        return

    st.dataframe(
        df[available],
        width="stretch",
        hide_index=True,
    )


def get_ticket_id(ticket: dict[str, Any]) -> int:
    """Extract the ticket ID."""
    return int(ticket["id"])


# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------

def show_overview(tickets: list[dict[str, Any]]) -> None:
    """Display the dashboard overview."""

    st.subheader("📊 Dashboard Overview")

    df = make_dataframe(tickets)

    if df.empty:
        st.info("No support tickets are available yet.")
        return

    total = len(df)
    open_count = metric_count(df, "status", "open")
    in_progress = metric_count(df, "status", "in_progress")
    resolved = metric_count(df, "status", "resolved")
    critical = metric_count(df, "priority", "critical")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Tickets", total)
    col2.metric("Open", open_count)
    col3.metric("In Progress", in_progress)
    col4.metric("Resolved", resolved)
    col5.metric("Critical", critical)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("#### Ticket Status Distribution")

        if "status" in df.columns:
            status_counts = (
                df["status"]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )
            st.bar_chart(status_counts)

    with right:
        st.markdown("#### Ticket Priority Distribution")

        if "priority" in df.columns:
            priority_counts = (
                df["priority"]
                .fillna("Not analyzed")
                .astype(str)
                .value_counts()
            )
            st.bar_chart(priority_counts)

    st.divider()
    st.markdown("#### 🕒 Recent Tickets")

    if "created_at" in df.columns:
        df = df.sort_values(
            "created_at",
            ascending=False,
            na_position="last",
        )

    display_ticket_table(df.head(10))


# ---------------------------------------------------------
# TICKET ANALYTICS
# ---------------------------------------------------------
def show_analytics(tickets: list[dict[str, Any]]) -> None:
    """Display analytics retrieved from the FastAPI analytics endpoint."""

    st.subheader("📈 Customer Support Analytics")

    try:
        analytics = api_call("get_analytics_summary")
    except APIClientError as exc:
        show_error(exc)
        return

    # -------------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # -------------------------------------------------

    st.markdown("### Key Performance Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Tickets", analytics.get("total_tickets", 0))
    c2.metric("Open Tickets", analytics.get("open_tickets", 0))
    c3.metric("In Progress", analytics.get("in_progress_tickets", 0))
    c4.metric("Resolution Rate", f"{analytics.get('resolution_rate', 0):.2f}%")

    c5, c6, c7, c8 = st.columns(4)

    c5.metric("Resolved", analytics.get("resolved_tickets", 0))
    c6.metric("Critical", analytics.get("critical_tickets", 0))
    c7.metric("Pending", analytics.get("pending_tickets", 0))
    c8.metric("Unassigned", analytics.get("unassigned_tickets", 0))

    st.divider()

    # -------------------------------------------------
    # STATUS AND PRIORITY
    # -------------------------------------------------

    st.markdown("### Ticket Distribution")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Status Distribution")

        status_data = analytics.get("status_distribution", {})

        if status_data:
            st.bar_chart(pd.Series(status_data, dtype="int64"))
        else:
            st.info("No status data available.")

    with col2:
        st.markdown("#### Priority Distribution")

        priority_data = analytics.get("priority_distribution", {})

        if priority_data:
            st.bar_chart(pd.Series(priority_data, dtype="int64"))
        else:
            st.info("No priority data available.")

    st.divider()

    # -------------------------------------------------
    # CATEGORY AND SENTIMENT
    # -------------------------------------------------

    st.markdown("### Customer Issue Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Category Distribution")

        category_data = analytics.get("category_distribution", {})

        if category_data:
            st.bar_chart(pd.Series(category_data, dtype="int64"))
        else:
            st.info("No category data available.")

    with col2:
        st.markdown("#### Customer Sentiment")

        sentiment_data = analytics.get("sentiment_distribution", {})

        if sentiment_data:
            st.bar_chart(pd.Series(sentiment_data, dtype="int64"))
        else:
            st.info("No sentiment predictions available.")

    st.divider()

    # -------------------------------------------------
    # AGENT PERFORMANCE
    # -------------------------------------------------

    st.markdown("### Agent Performance")

    agent_data = analytics.get("agent_performance", [])

    if agent_data:
        agent_df = pd.DataFrame(agent_data)

        required_columns = [
            "agent_name",
            "team",
            "is_active",
            "assigned_tickets",
            "resolved_tickets",
        ]

        available_columns = [
            col for col in required_columns if col in agent_df.columns
        ]

        if available_columns:
            st.dataframe(
                agent_df[available_columns].rename(columns={
                    "agent_name": "Agent",
                    "team": "Team",
                    "is_active": "Active",
                    "assigned_tickets": "Assigned Tickets",
                    "resolved_tickets": "Resolved Tickets",
                }),
                width="stretch",
                hide_index=True,
            )

        if "agent_name" in agent_df.columns and "assigned_tickets" in agent_df.columns:
            st.markdown("#### Assigned Tickets by Agent")

            workload = agent_df.set_index("agent_name")[
                "assigned_tickets"
            ]

            st.bar_chart(workload)

        if "agent_name" in agent_df.columns and "resolved_tickets" in agent_df.columns:
            st.markdown("#### Resolved Tickets by Agent")

            resolved = agent_df.set_index("agent_name")[
                "resolved_tickets"
            ]

            st.bar_chart(resolved)

    else:
        st.info("No agent performance data available.")

    st.divider()

    # -------------------------------------------------
    # DAILY TICKET TRENDS
    # -------------------------------------------------

    st.markdown("### Ticket Creation Trends")

    daily_data = analytics.get("daily_trends", {})

    if daily_data:
        daily_df = pd.DataFrame(
            list(daily_data.items()),
            columns=["Date", "Tickets Created"],
        )

        daily_df["Date"] = pd.to_datetime(
            daily_df["Date"],
            errors="coerce",
        )

        daily_df = (
            daily_df.dropna()
            .sort_values("Date")
            .set_index("Date")
        )

        if not daily_df.empty:
            st.line_chart(daily_df)
        else:
            st.info("No valid daily trend data available.")

    else:
        st.info("No ticket creation trends available.")

    st.divider()

    # -------------------------------------------------
    # TICKET TABLE
    # -------------------------------------------------

    st.markdown("### Ticket Records")

    df = make_dataframe(tickets)

    if not df.empty:
        display_ticket_table(df)
    else:
        st.info("No ticket records available.")

    st.caption(
        "Analytics are retrieved from the FastAPI analytics endpoint."
    )



# TICKET MANAGEMENT
def show_ticket_management(tickets: list[dict[str, Any]],) -> None:
    """Allow agents to inspect and manage tickets."""

    st.subheader("🎫 Ticket Management")

    df = make_dataframe(tickets)

    if df.empty:
        st.info("There are no tickets to manage.")
        return

    search = st.text_input(
        "Search tickets by subject or customer",
        placeholder="Enter ticket subject or customer name...",
    )

    filtered = df.copy()

    if search:
        search_columns = [
            col
            for col in ["subject", "customer_name", "customer_email"]
            if col in filtered.columns
        ]

        if search_columns:
            mask = pd.Series(False, index=filtered.index)

            for column in search_columns:
                mask |= (
                    filtered[column]
                    .fillna("")
                    .astype(str)
                    .str.contains(search, case=False, na=False)
                )

            filtered = filtered[mask]

    if "status" in filtered.columns:
        statuses = sorted(
            filtered["status"].dropna().astype(str).unique().tolist()
        )

        selected_statuses = st.multiselect(
            "Filter by status",
            statuses,
            default=statuses,
        )

        filtered = filtered[
            filtered["status"].astype(str).isin(selected_statuses)
        ]

    st.markdown(f"**Matching tickets: {len(filtered)}**")
    display_ticket_table(filtered)

    st.divider()
    st.markdown("### Inspect a Ticket")

    ticket_options = {
        f"#{get_ticket_id(ticket)} - "
        f"{ticket.get('subject', 'No subject')}": get_ticket_id(ticket)
        for ticket in tickets
        if ticket.get("id") is not None
    }

    if not ticket_options:
        st.info("No valid ticket IDs found.")
        return

    selected_label = st.selectbox(
        "Select ticket",
        list(ticket_options.keys()),
    )

    ticket_id = ticket_options[selected_label]

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Load Ticket Details",width="stretch"):
            try:
                details = api_call("get_agent_ticket", ticket_id)
                st.session_state["selected_ticket_details"] = details
                st.session_state["selected_ticket_id"] = ticket_id
            except APIClientError as exc:
                show_error(exc)

    with col2:
        if st.button("View Ticket History",width="stretch"):
            try:
                history = api_call("get_agent_ticket_history", ticket_id)
                st.session_state["ticket_history"] = history
                st.session_state["history_ticket_id"] = ticket_id
            except APIClientError as exc:
                show_error(exc)

    details = st.session_state.get("selected_ticket_details")

    if (
        details
        and st.session_state.get("selected_ticket_id") == ticket_id
    ):
        st.markdown("#### Ticket Details")
        st.json(details)

    history = st.session_state.get("ticket_history")
    if (
        history is not None
        and st.session_state.get("history_ticket_id") == ticket_id
    ):
        st.markdown("#### Ticket Status History")
        st.json(history)
    
    # -------------------------------------------------
    # CUSTOMER-AGENT CONVERSATION
    # -------------------------------------------------
    st.divider()

    st.markdown("### Customer-Agent Conversation")

    try:
        interactions = api_call(
            "get_agent_ticket_interactions",
             ticket_id,)

        if not interactions:
            st.info("No messages in this conversation yet.")

        else:
            for interaction in interactions:
                sender_type = interaction.get("sender_type","unknown",).lower()
                sender_id = (
                    interaction.get("customer_id")
                    if sender_type == "customer"
                    else interaction.get("agent_id")
                )

                if sender_type == "customer":
                    with st.chat_message("user"):
                        st.markdown("**Customer**")
                        st.write(interaction.get("message", ""))
                        st.caption(f"Customer ID: {sender_id} | "f"{interaction.get('created_at', '')}")

                else:
                    with st.chat_message("assistant"):
                        st.markdown("**Support Agent**")
                        st.write(interaction.get("message", ""))
                        st.caption(f"Agent ID: {sender_id} | "f"{interaction.get('created_at', '')}")

    except APIClientError as exc:
        show_error(exc)

    st.markdown("#### Send a Reply")

    with st.form(key=f"agent_reply_form_{ticket_id}"):

        reply_message = st.text_area(
            "Reply to customer",
            placeholder="Write your response here...",
            height=120,
        )

        send_reply = st.form_submit_button(
            "Send Reply",
            type="primary",
            use_container_width=True,
        )

        if send_reply:
            if not reply_message.strip():
                st.warning("Please enter a reply before sending.")

            else:
                try:
                    api_call(
                        "create_agent_ticket_interaction",
                        ticket_id,
                        reply_message,
                    )
                    st.success("Your reply was sent successfully!")
                    st.rerun()
                except APIClientError as exc:
                    show_error(exc)
    st.divider()
    st.markdown("### Update Ticket Status")
    current_ticket = next(
        (
            ticket
            for ticket in tickets
            if get_ticket_id(ticket) == ticket_id
        ),
        {},
    )

    current_status = str(current_ticket.get("status", "open")).lower()

    if current_status not in STATUSES:
        current_status = "open"

    new_status = st.selectbox(
        "New status",
        STATUSES,
        index=STATUSES.index(current_status),
        key=f"new_status_{ticket_id}",
    )

    if st.button(
        "Update Status",
        type="primary",
        key=f"update_status_{ticket_id}",
    ):
        try:
            api_call(
                "update_ticket_status",
                ticket_id,
                new_status,
            )
            st.success("Ticket status updated successfully.")
            refresh_tickets()
            st.rerun()
        except APIClientError as exc:
            show_error(exc)


# ---------------------------------------------------------
# AI INSIGHTS
# ---------------------------------------------------------

def show_ai_insights(tickets: list[dict[str, Any]],) -> None:
    """Display AI analysis and suggested responses."""

    st.subheader("🤖 AI Ticket Intelligence")

    if not tickets:
        st.info("No tickets available for AI analysis.")
        return

    ticket_options = {
        f"#{get_ticket_id(ticket)} - "
        f"{ticket.get('subject', 'No subject')}": get_ticket_id(ticket)
        for ticket in tickets
        if ticket.get("id") is not None
    }

    if not ticket_options:
        st.info("No valid ticket IDs found.")
        return

    selected_label = st.selectbox(
        "Select a ticket for AI analysis",
        list(ticket_options.keys()),
        key="ai_ticket_select",
    )

    ticket_id = ticket_options[selected_label]

    st.caption(
        "Run the backend AI analysis to classify the ticket, "
        "predict priority and generate response recommendations."
    )

    if st.button(
        "✨ Analyze Ticket with AI",
        type="primary",
        width="stretch",
    ):
        try:
            with st.spinner("Analyzing ticket..."):
                result = api_call("analyze_ticket", ticket_id)

            st.session_state["ai_result"] = result
            st.session_state["ai_result_ticket_id"] = ticket_id

            st.success("AI analysis completed.")

        except APIClientError as exc:
            show_error(exc)

    result = st.session_state.get("ai_result")

    if (
        result is not None
        and st.session_state.get("ai_result_ticket_id") == ticket_id
    ):
        st.divider()
        st.markdown("### AI Analysis Results")

        if isinstance(result, dict):
            # Display common prediction fields when available.
            prediction_fields = [
                "category",
                "priority",
                "sentiment",
                "intent",
                "recommended_team",
                "recommended_agent",
            ]

            available_fields = {
                key: result[key]
                for key in prediction_fields
                if key in result
            }

            if available_fields:
                cols = st.columns(min(3, len(available_fields)))

                for index, (key, value) in enumerate(
                    available_fields.items()
                ):
                    cols[index % len(cols)].metric(
                        key.replace("_", " ").title(),
                        str(value),
                    )

            st.markdown("#### Complete AI Analysis")
            st.json(result)

            st.info(
                "AI-generated responses are suggestions only. "
                "A support agent must review and approve a response "
                "before sending it to a customer."
            )
        else:
            st.write(result)


def main() -> None:
    """Run the Streamlit dashboard."""

    if not require_agent_login():
        return

    agent = st.session_state.get("agent", {})

    st.title("🎧 AI Customer Support Intelligence")

    st.sidebar.success(
        f"Logged in: {agent.get('name', 'Support Agent')}"
    )

    if st.sidebar.button("Logout"):
        st.session_state.pop("agent_access_token", None)
        st.session_state.pop("agent", None)
        st.session_state.pop("selected_ticket_details", None)
        st.session_state.pop("selected_ticket_id", None)
        st.session_state.pop("ticket_history", None)
        st.session_state.pop("history_ticket_id", None)
        st.session_state.pop("ai_result", None)
        st.session_state.pop("ai_result_ticket_id", None)
        st.rerun()

    st.caption("AI-Powered Customer Support & Ticket Automation System")
    st.sidebar.title("🎧 Support Center")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Ticket Analytics",
            "Ticket Management",
            "AI Insights",
        ],
    )

    st.sidebar.divider()

    st.sidebar.caption("Backend connection")
    st.sidebar.code(
        os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        language="text",
    )

    if st.sidebar.button("🔄 Refresh Dashboard"):
        refresh_tickets()
        st.rerun()

    try:
        tickets = load_tickets(st.session_state["agent_access_token"])

    except APIClientError as exc:
        st.error(
            "Cannot connect to the FastAPI backend. "
            "Please check that the backend is running."
        )
        st.code(str(exc))
        st.info(
            "Start FastAPI first, then refresh this dashboard."
        )
        return

    if page == "Overview":
        show_overview(tickets)

    elif page == "Ticket Analytics":
        show_analytics(tickets)

    elif page == "Ticket Management":
        show_ticket_management(tickets)

    elif page == "AI Insights":
        show_ai_insights(tickets)


if __name__ == "__main__":
    main()
