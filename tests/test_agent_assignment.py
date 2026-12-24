from src.database import SessionLocal
from src.ml.ticket_classifier import find_support_agent

db = SessionLocal()

try:
    teams = [
        "Billing",
        "Technical Support",
        "Account Management",
        "Product Support",
    ]

    for team in teams:
        agent = find_support_agent(team, db)

        if agent:
            print(f"{team}: {agent.name} (ID: {agent.id})")
        else:
            print(f"{team}: No active agent found")

finally:
    db.close()
