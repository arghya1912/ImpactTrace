from functools import wraps
from time import perf_counter

from langsmith import traceable


def observe(
    name: str,
    input_fields: tuple = (),
    capture_outputs: bool = False
):

    def decorate(func):

        @wraps(func)
        def timed(*args, **kwargs):

            start = perf_counter()

            try:
                return func(*args, **kwargs)

            finally:
                elapsed = perf_counter() - start

                print(
                    f"[Timing] {name}: {elapsed:.3f} seconds",
                    flush=True
                )

        return traceable(
            name=name,
            run_type="chain",
            process_inputs=lambda inputs: {
                key: value
                for key, value in inputs.items()
                if key in input_fields
            },
            process_outputs=lambda outputs: (
                outputs if capture_outputs else {}
            )
        )(timed)

    return decorate