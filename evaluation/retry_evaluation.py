from unittest.mock import Mock, patch

from google.genai import errors

from generation.retry_policy import (
    call_with_retry
)


def main():

    unavailable = errors.ServerError(
        503,
        {
            "error": {
                "code": 503,
                "message": "Temporarily unavailable",
                "status": "UNAVAILABLE"
            }
        }
    )

    bad_request = errors.ClientError(
        400,
        {
            "error": {
                "code": 400,
                "message": "Invalid request",
                "status": "INVALID_ARGUMENT"
            }
        }
    )

    with patch(
        "generation.retry_policy.time.sleep"
    ) as sleep:

        # Temporary failure followed by success
        operation = Mock(
            side_effect=[
                unavailable,
                unavailable,
                "success"
            ]
        )

        result = call_with_retry(
            operation,
            stage="test_recovery"
        )

        assert result == "success"
        assert operation.call_count == 3
        assert sleep.call_count == 2

        print("\nTransient failure recovery passed")

        sleep.reset_mock()

        # Persistent server failure
        operation = Mock(
            side_effect=unavailable
        )

        try:

            call_with_retry(
                operation,
                stage="test_exhaustion"
            )

        except errors.ServerError:

            assert operation.call_count == 3
            assert sleep.call_count == 2

        else:

            raise AssertionError(
                "Expected retry exhaustion"
            )

        print("\nBounded retries validation passed")

        sleep.reset_mock()

        # Permanent client error
        operation = Mock(
            side_effect=bad_request
        )

        try:

            call_with_retry(
                operation,
                stage="test_permanent_error"
            )

        except errors.ClientError:

            assert operation.call_count == 1
            sleep.assert_not_called()

        else:

            raise AssertionError(
                "Expected permanent error"
            )

        print("\nPermanent error rejection passed")

    print("\nRetry policy validation passed")


if __name__ == "__main__":
    main()