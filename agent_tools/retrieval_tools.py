from pydantic import BaseModel, ConfigDict, Field
from google.genai import types

from graph.graph_retrieval import (
    get_affected_services,
    get_rpc_callers,
    get_kafka_topic_participants
)

from embeddings.gemini_embedding import (
    encode_gemini_query
)

from retrieval.qdrant_retrieval import (
    search_qdrant_dense
)

from retrieval.evidence_quality import (
    is_low_information
)

from observability.tracing import observe


class ToolArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")


class ImpactArguments(ToolArguments):

    service_name: str
    max_hops: int = Field(
        default=2,
        ge=1,
        le=3
    )


class RPCArguments(ToolArguments):

    qualified_name: str


class KafkaArguments(ToolArguments):

    topic_name: str
    manifest: str


class DocumentArguments(ToolArguments):

    query: str = Field(min_length=1, max_length=1000)
    service_name: str = ""
    top_k: int = Field(default=5, ge=1, le=5)


TOOL_SPECS = {

    "analyze_service_impact": (
        ImpactArguments,
        "Find potential downstream affected services "
        "using static configured dependency paths."
    ),

    "find_rpc_callers": (
        RPCArguments,
        "Find candidate callers of a fully qualified "
        "RPC method, including source evidence."
    ),

    "find_kafka_participants": (
        KafkaArguments,
        "Find candidate producers and consumers "
        "of a Kafka topic in a specific manifest."
    ),

    "search_documentation": (
        DocumentArguments,
        "Retrieve relevant documentation, optionally "
        "restricted to a particular indexed service."
    )
}


def get_gemini_tools():

    declarations = []

    for name, (schema, description) in TOOL_SPECS.items():

        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=description,
                parameters_json_schema=(
                    schema.model_json_schema()
                )
            )
        )

    return [
        types.Tool(
            function_declarations=declarations
        )
    ]


class ImpactTraceToolbox:

    def __init__(
        self,
        graph_driver,
        registry,
        repo_id,
        qdrant_client=None,
        gemini_client=None,
        index_manifest=None
    ):

        self.graph_driver = graph_driver
        self.registry = registry
        self.repo_id = repo_id
        self.qdrant_client = qdrant_client
        self.gemini_client = gemini_client
        self.index_manifest = index_manifest

    def validate_service(self, name):

        if name not in self.registry["services"]:

            raise ValueError(
                f"Unknown indexed service: {name}"
            )

    def analyze_service_impact(
        self,
        service_name,
        max_hops=2
    ):

        self.validate_service(service_name)

        return get_affected_services(
            driver=self.graph_driver,
            repo_id=self.repo_id,
            service_name=service_name,
            manifest="compose.yaml",
            additional_manifests=["compose.full.yaml"],
            max_hops=max_hops
        )

    def find_rpc_callers(self, qualified_name):

        if qualified_name not in self.registry["rpc_methods"]:

            raise ValueError(
                f"Unknown RPC method: {qualified_name}"
            )

        return get_rpc_callers(
            driver=self.graph_driver,
            repo_id=self.repo_id,
            qualified_name=qualified_name
        )

    def find_kafka_participants(
        self,
        topic_name,
        manifest
    ):

        if {
            "topic": topic_name,
            "manifest": manifest
        } not in self.registry["kafka_topics"]:

            raise ValueError(
                "Unknown Kafka topic or manifest"
            )

        return get_kafka_topic_participants(
            driver=self.graph_driver,
            repo_id=self.repo_id,
            topic_name=topic_name,
            manifest=manifest
        )

    def search_documentation(
        self,
        query,
        service_name="",
        top_k=5
    ):

        if not query.strip():
            raise ValueError("Empty search query")

        if (
            self.qdrant_client is None
            or self.gemini_client is None
            or self.index_manifest is None
        ):
            raise RuntimeError(
                "Document retrieval is not configured"
            )

        service_ids = None

        if service_name:

            self.validate_service(service_name)

            service_ids = [
                f"{self.repo_id}::service::{service_name}"
            ]

        vector = encode_gemini_query(
            self.gemini_client,
            query
        )

        candidates = search_qdrant_dense(
            client=self.qdrant_client,
            query_vector=vector,
            manifest=self.index_manifest,
            service_ids=service_ids,
            top_k=15
        )

        return [
            document
            for document in candidates
            if not is_low_information(document)
        ][:top_k]

    @observe(
        "tool_execution",
        input_fields=("name", "arguments"),
        capture_outputs=True
    )
    def execute(self, name, arguments):

        if name not in TOOL_SPECS:

            raise ValueError(
                f"Unknown tool: {name}"
            )

        schema, _ = TOOL_SPECS[name]

        validated_arguments = schema.model_validate(
            arguments
        )

        handlers = {
            "analyze_service_impact":
                self.analyze_service_impact,

            "find_rpc_callers":
                self.find_rpc_callers,

            "find_kafka_participants":
                self.find_kafka_participants,

            "search_documentation":
                self.search_documentation
        }

        result = handlers[name](
            **validated_arguments.model_dump()
        )

        return {
            "tool": name,
            "arguments": (
                validated_arguments.model_dump()
            ),
            "result": result
        }