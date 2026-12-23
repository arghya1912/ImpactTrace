ROLE_PERMISSIONS = {
    "developer": frozenset({
        "search_documentation",
        "analyze_service_impact",
        "find_rpc_callers",
        "find_kafka_participants"
    }),

    "support": frozenset({
        "search_documentation",
        "analyze_service_impact"
    }),

    "guest": frozenset({
        "search_documentation"
    })
}


def get_allowed_tools(role: str):

    if role not in ROLE_PERMISSIONS:
        raise PermissionError(
            f"Unknown role: {role}"
        )

    return ROLE_PERMISSIONS[role]


def authorize_tool_call(
    role: str,
    tool_name: str
):

    allowed_tools = get_allowed_tools(role)

    if tool_name not in allowed_tools:

        raise PermissionError(
            f"Role '{role}' cannot execute "
            f"tool '{tool_name}'"
        )


def execute_authorized(
    toolbox,
    role: str,
    name: str,
    arguments: dict
):

    authorize_tool_call(role, name)

    return toolbox.execute(
        name,
        arguments
    )