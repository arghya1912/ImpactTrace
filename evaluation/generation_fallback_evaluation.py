import os
import json

from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors

from generation.answer_generator import (
    generate_grounded_answer
)


evidence = [
    {
        "id": "G1",
        "kind": "graph",
        "data": {
            "relationship": "CONFIGURED_ENDPOINT",
            "service": "checkout",
            "target": "payment",
            "path": ["checkout", "payment"]
        }
    },
    {
        "id": "G2",
        "kind": "graph",
        "data": {
            "relationship": "CONFIGURED_ENDPOINT",
            "service": "frontend",
            "target": "payment",
            "path": [
                "frontend",
                "checkout",
                "payment"
            ]
        }
    }
]

retrieval_result = {
    "query": "What could be affected if payment changes?"
}

provider_error = errors.ServerError(
    503,
    {
        "error": {
            "code": 503,
            "message": "Simulated unavailable error",
            "status": "UNAVAILABLE"
        }
    }
)

permanent_error = errors.ClientError(
    400,
    {
        "error": {
            "code": 400,
            "message": "Simulated invalid argument",
            "status": "INVALID_ARGUMENT"
        }
    }
)


with (
    patch.dict(
        os.environ,
        {"IMPACTTRACE_EVIDENCE_ONLY": "0"}
    ),
    patch(
        "generation.answer_generator.build_evidence_catalog",
        return_value=evidence
    )
):

    # Test 1: Temporary provider failure
    with patch(
        "generation.answer_generator.generate_content_traced",
        side_effect=provider_error
    ):

        result = generate_grounded_answer(
            None,
            retrieval_result
        )

        claims = result["answer"]["claims"]

        assert len(claims) == 2

        assert claims[0]["evidence_ids"] == ["G1"]
        assert claims[1]["evidence_ids"] == ["G2"]

        assert result["evidence"] == evidence

        assert "Evidence-only" in (
            result["answer"]["limitations"][0]
        )

        print("Temporary failure fallback passed")

    # Test 2: Permanent provider failure
    with patch(
        "generation.answer_generator.generate_content_traced",
        side_effect=permanent_error
    ):

        try:

            generate_grounded_answer(
                None,
                retrieval_result
            )

        except errors.ClientError:

            print("Permanent error propagation passed")

        else:

            raise AssertionError(
                "Permanent error should not be hidden"
            )

    # Test 3: Normal generation
    with patch(
        "generation.answer_generator.generate_content_traced",
        return_value=SimpleNamespace(
            text=json.dumps({
                "claims": [
                    {
                        "text": (
                            "Checkout has a configured "
                            "dependency on payment."
                        ),
                        "evidence_ids": ["G1"]
                    }
                ],
                "limitations": []
            })
        )
    ):

        result = generate_grounded_answer(
            None,
            retrieval_result
        )

        assert len(result["answer"]["claims"]) == 1
        assert result["answer"]["limitations"] == []

        print("Normal generation passed")


# Test 4: Documentation-only fallback
document_evidence = [{
    "id": "D1",
    "kind": "document",
    "source_url": "https://example.com",
    "content": "Sample indexed documentation."
}]

with (
    patch.dict(
        os.environ,
        {"IMPACTTRACE_EVIDENCE_ONLY": "0"}
    ),
    patch(
        "generation.answer_generator.build_evidence_catalog",
        return_value=document_evidence
    ),
    patch(
        "generation.answer_generator.generate_content_traced",
        side_effect=provider_error
    )
):

    result = generate_grounded_answer(
        None,
        retrieval_result
    )

    assert result["answer"]["claims"] == []
    assert result["evidence"] == document_evidence

    print("Documentation evidence preservation passed")


print("Generation fallback validation passed")