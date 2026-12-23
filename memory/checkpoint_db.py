import os

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv(dotenv_path=".env")


def open_checkpointer():

    uri = os.environ["POSTGRES_URI"]

    return PostgresSaver.from_conn_string(uri)


if __name__ == "__main__":

    print("Connecting to PostgreSQL...", flush=True)

    with open_checkpointer() as checkpointer:

        checkpointer.setup()

        print("Checkpoint tables initialized")
        print("PostgreSQL checkpoint validation passed")