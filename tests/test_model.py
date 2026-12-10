import jax
import jax.numpy as jnp

from src.model import (init_params, count_parameters, print_parameter_breakdown,)

def test_parameter_initialization():
    key = jax.random.PRNGKey(0)
    params = init_params(key)
    actual_count = count_parameters(params)
    print("Actual parameter count:", f"{actual_count:,}")

    assert actual_count == 10_557_696

    assert len(params["blocks"]) == 12

    assert params["tok_emb"].shape == (4096, 256)
    assert params["pos_emb"].shape == (256, 256)

    block = params["blocks"]["block_0"]

    assert block["attn"]["Wq"].shape == (256, 256)
    assert block["mlp"]["W1"].shape == (256, 1024)

    print_parameter_breakdown()

    print("\nParameter initialization test: PASSED")


if __name__ == "__main__":
    test_parameter_initialization()
