"""Chat with the DocSage agent. Each run of this script is one conversation (one thread)."""

import sys
import uuid
from pathlib import Path

from agent.graph import agent
from agent.state import initial_state


def ask(question, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    state = {}
    for step in agent.stream(initial_state(question), config, stream_mode="updates"):
        for node, update in step.items():
            print(f"-> {node}")
            if node == "contextualize" and update:
                print(f"   standalone: {update['question']}")
            if node == "classify":
                print(f"   intent: {update['intent']}")
            if node == "grade":
                print(f"   relevant: {update['relevant']}")
            if node == "rewrite":
                print(f"   new query: {update['query']}")
            state.update(update or {})

    print("\n" + state["answer"])
    if state["docs"]:
        print("\nSources:")
        for name in dict.fromkeys(Path(d.metadata["source"]).name for d in state["docs"]):
            print("  -", name)


def main():
    thread_id = str(uuid.uuid4())   # one conversation per run
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]), thread_id)
        return

    print("Chat with DocSage (press Enter on an empty line to quit).")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            break
        ask(question, thread_id)


if __name__ == "__main__":
    main()