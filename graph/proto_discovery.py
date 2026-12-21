from pathlib import Path
from tempfile import TemporaryDirectory
from grpc_tools import protoc
from google.protobuf import descriptor_pb2
import grpc_tools


def extract_proto_apis(repo_path: Path, proto_file: str) -> list:

    repo_path = repo_path.resolve()
    proto_path = (repo_path / proto_file).resolve()

    if not proto_path.is_relative_to(repo_path):
        raise ValueError("Proto file must be inside repository")

    standard_include = Path(grpc_tools.__file__).parent / "_proto"

    with TemporaryDirectory() as temp:

        descriptor_path = Path(temp) / "descriptor.pb"

        status = protoc.main([
            "grpc_tools.protoc",
            f"-I{proto_path.parent}",
            f"-I{repo_path}",
            f"-I{standard_include}",
            f"--descriptor_set_out={descriptor_path}",
            "--include_source_info",
            str(proto_path)
        ])

        if status != 0:
            raise RuntimeError("Protobuf compilation failed")

        descriptors = descriptor_pb2.FileDescriptorSet()
        descriptors.ParseFromString(descriptor_path.read_bytes())

    apis = []

    for file in descriptors.file:

        locations = {
            tuple(location.path): location.span[0] + 1
            for location in file.source_code_info.location
            if location.span
        }

        for i, service in enumerate(file.service):

            for j, method in enumerate(service.method):

                apis.append({
                    "package": file.package,
                    "proto_service": service.name,
                    "method": method.name,
                    "request_type": method.input_type,
                    "response_type": method.output_type,
                    "protocol": "gRPC",
                    "evidence": {
                        "file": str(proto_path.relative_to(repo_path)),
                        "line": locations.get((6, i, 2, j))
                    }
                })

    return apis