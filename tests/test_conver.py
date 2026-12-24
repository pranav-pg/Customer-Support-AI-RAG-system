from src.rag.conversation import ConversationMemory

def test_conversation_memory() -> None:
    memory = ConversationMemory(max_messages=10)

    conversation_id = "customer_001"

    memory.add_message(
        conversation_id,
        "user",
        "How can I request a refund?"
    )

    memory.add_message(
        conversation_id,
        "assistant",
        "Go to the Orders section."
    )

    memory.add_message(
        conversation_id,
        "user",
        "How long does it take?"
    )

    history = memory.get_history(conversation_id)

    assert len(history) == 3
    assert history[0]["role"] == "user"
    assert history[2]["content"] == "How long does it take?"

    print("Conversation memory test passed.")
    print(history)


if __name__ == "__main__":
    test_conversation_memory()
