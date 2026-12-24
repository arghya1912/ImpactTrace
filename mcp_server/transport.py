import os
import sys

from pathlib import Path

from dotenv import load_dotenv
from mcp import StdioServerParameters


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORWARDED_PREFIXES = (
    "NEO4J_",
    "QDRANT_",
    "GEMINI_",
    "LANGSMITH_",
    "LANGCHAIN_"
)


def build_server_parameters(role):

    load_dotenv(
        dotenv_path=PROJECT_ROOT / ".env",
        override=False
    )

    if role not in {"developer", "support", "guest"}:
        raise ValueError("Invalid MCP role")

    server_env = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(FORWARDED_PREFIXES)
    }

    for key in ("NEO4J_URI", "GEMINI_API_KEY"):

        if not server_env.get(key):
            raise RuntimeError(
                f"MCP configuration missing: {key}"
            )

    server_env["IMPACTTRACE_MCP_ROLE"] = role

    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-u",
            "-m",
            "mcp_server.server"
        ],
        env=server_env,
        cwd=PROJECT_ROOT
    )