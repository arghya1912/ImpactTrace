import re
from pathlib import Path


def extract_go_rpc_references(
    repo_path: Path,
    services: list,
    apis: list
) -> list:

    repo_path = repo_path.resolve()

    # Build the known protobuf contract registry
    contracts = {}

    for api in apis:
        name = api["proto_service"]
        package = api["package"]

        contracts[name] = f"{package}.{name}" if package else name

    patterns = {
        "REGISTERS_RPC_SERVICE": re.compile(
            r"\bRegister([A-Za-z0-9_]+)Server\s*\("
        ),
        "USES_RPC_CONTRACT": re.compile(
            r"\bNew([A-Za-z0-9_]+)Client\s*\("
        )
    }

    references = []

    for service in services:

        source_dir = service.get("source_dir_candidate")

        if not source_dir or source_dir == ".":
            continue

        directory = (repo_path / source_dir).resolve()

        if not directory.is_relative_to(repo_path):
            continue

        for file in directory.rglob("*.go"):

            # Exclude tests and generated protobuf code
            if file.name.endswith(("_test.go", ".pb.go")):
                continue

            if not file.resolve().is_relative_to(repo_path):
                continue

            content = file.read_text(
                encoding="utf-8", errors="replace"
            )

            references.extend(
                extract_rpc_method_calls(
                    content,
                    service["name"],
                    str(file.relative_to(repo_path)),
                    apis
                )
            )

            for line_no, line in enumerate(
                content.splitlines(), start=1
            ):
                for relationship, pattern in patterns.items():

                    for match in pattern.finditer(line):

                        contract = match.group(1)

                        if contract not in contracts:
                            continue

                        references.append({
                            "source": service["name"],
                            "target": contracts[contract],
                            "relationship": relationship,
                            "evidence": {
                                "file": str(file.relative_to(repo_path)),
                                "line": line_no
                            }
                        })

    return references


def extract_rpc_method_calls(
    content: str,
    source: str,
    file_path: str,
    apis: list
) -> list:

    contracts = {}

    for api in apis:
        contracts.setdefault(api["proto_service"], {})[
            api["method"]
        ] = ".".join(filter(None, [
            api["package"],
            api["proto_service"],
            api["method"]
        ]))

    assignment_pattern = re.compile(
        r"(?<![\w.])"
        r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
        r"\s*(?::=|=)\s*"
        r"(?:[A-Za-z_]\w*\.)?"
        r"New([A-Za-z_]\w*)Client\s*\("
    )

    bindings = {}
    lines = content.splitlines()

    # Pass 1: Identify receiver-to-contract mappings
    for line in lines:
        for match in assignment_pattern.finditer(line):

            receiver, contract = match.groups()

            if contract in contracts:
                is_field = "." in receiver
                name = receiver.rsplit(".", 1)[-1]

                bindings.setdefault(
                    (is_field, name), set()
                ).add(contract)

    references = []

    # Pass 2: Identify method invocations
    for (is_field, name), candidates in bindings.items():

        if len(candidates) != 1:
            continue

        contract = next(iter(candidates))

        if is_field:
            receiver_pattern = (
                r"(?:[A-Za-z_]\w*\.)+" + re.escape(name)
            )
        else:
            receiver_pattern = re.escape(name)

        call_pattern = re.compile(
            rf"(?<![\w.]){receiver_pattern}"
            r"\.([A-Za-z_]\w*)\s*\("
        )

        for line_no, line in enumerate(lines, start=1):

            for match in call_pattern.finditer(line):

                method = match.group(1)

                if method not in contracts[contract]:
                    continue

                references.append({
                    "source": source,
                    "target": contracts[contract][method],
                    "relationship": "RPC_CALL_CANDIDATE",
                    "evidence": {
                        "file": file_path,
                        "line": line_no
                    }
                })

    return references