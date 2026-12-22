from orchestration.local_router import try_local_route


REGISTRY = {
    "services": [
        "payment",
        "checkout",
        "frontend",
        "kafka",
        "accounting"
    ]
}


CASES = [
    (
        "Which services directly depend on payment?",
        ("dependencies", "payment", 1)
    ),
    (
        "What depends on checkout?",
        ("dependencies", "checkout", 2)
    ),
    (
        "What could be affected if the payment API changes?",
        ("impact", "payment", 2)
    ),
    (
        "What depends on xyz-service?",
        ("clarify", "", 2)
    ),
    (
        "How can checkout create a custom tracing span?",
        None
    ),
    (
        "Who calls PaymentService.Charge?",
        None
    ),
    (
        "Who produces and consumes the Kafka orders topic?",
        None
    ),
    (
        "Which services directly depend on payment "
        "and how does checkout handle failures?",
        None
    )
]


passed = 0
local_matches = 0

for question, expected in CASES:

    decision = try_local_route(
        question,
        REGISTRY
    )

    actual = (
        (
            decision["route"],
            decision["entity"],
            decision["max_hops"]
        )
        if decision is not None
        else None
    )

    passed += int(actual == expected)
    local_matches += int(decision is not None)

    print("\nQuestion:", question)
    print("Expected:", expected)
    print("Actual:", actual)
    print("Passed:", actual == expected)


print("\nLocal routing validation:")
print(f"Passed: {passed}/{len(CASES)}")

print(
    "Local routing coverage:",
    f"{local_matches / len(CASES):.2%}"
)

assert passed == len(CASES)