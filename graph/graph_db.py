import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


def get_driver():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(
            os.environ["NEO4J_USERNAME"],
            os.environ["NEO4J_PASSWORD"]
        )
    )


if __name__ == "__main__":

    with get_driver() as driver:
        driver.verify_connectivity()
        print("Neo4j connection successful!")