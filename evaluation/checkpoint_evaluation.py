import sys

from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END

from memory.checkpoint_db import open_checkpointer


class TestState(TypedDict):

    message: str
    history: Annotated[list[str], add]


def record_message(state):

    return {
        "history": [state["message"]]
    }


def main():

    thread_id = sys.argv[1]
    message = " ".join(sys.argv[2:])

    builder = StateGraph(TestState)

    builder.add_node(
        "record_message",
        record_message
    )

    builder.add_edge(START, "record_message")
    builder.add_edge("record_message", END)

    with open_checkpointer() as checkpointer:

        graph = builder.compile(
            checkpointer=checkpointer
        )

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        previous = graph.get_state(config)

        print(
            "Previous history:",
            previous.values.get("history", [])
        )

        result = graph.invoke(
            {"message": message},
            config=config
        )

        print("Thread ID:", thread_id)
        print("Current history:", result["history"])


if __name__ == "__main__":
    main()