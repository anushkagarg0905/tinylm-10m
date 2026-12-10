import jax
import jax.numpy as jnp
import jax
import jax.numpy as jnp

from src.model import (
    D_MODEL,
    init_params,
    project_qkv,
    compute_attention_scores,
    create_causal_mask,
    apply_causal_mask,
    compute_attention_weights,
    apply_attention_to_values,
    merge_attention_heads,
    apply_output_projection,
    causal_multi_head_attention,
)

def test_qkv_projection():

    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal( jax.random.PRNGKey(1), (2, 16, 256) )  # dummy input

    attn_params = params["blocks"]["block_0"]["attn"]

    q, k, v = project_qkv(x, attn_params)

    print("Q shape:", q.shape)
    print("K shape:", k.shape)
    print("V shape:", v.shape)

    expected_shape = (2, 8, 16, 32)

    assert q.shape == expected_shape
    assert k.shape == expected_shape
    assert v.shape == expected_shape

    print("QKV projection test: PASSED")


def test_attention_scores():

    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal(
        jax.random.PRNGKey(1),
        (2, 16, 256)
    )

    attn_params = params["blocks"]["block_0"]["attn"]
    q, k, v = project_qkv(x, attn_params)
    scores = compute_attention_scores(q, k)
    print("Attention scores shape:", scores.shape)

    assert scores.shape == (2, 8, 16, 16)
    assert jax.numpy.all(jax.numpy.isfinite(scores))
    print("Attention scores test: PASSED")


from src.model import (
    create_causal_mask,
    apply_causal_mask,
)


def test_causal_mask():

    seq_len = 4
    mask = create_causal_mask(seq_len)

    print("Causal mask:")
    print(mask)

    expected = jnp.array([
        [0, 1, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ])

    # Check which positions are masked
    assert jnp.array_equal(
        mask == jnp.finfo(jnp.float32).min,
        expected == 1
    )

    # Check lower triangle and diagonal
    assert jnp.all(jnp.diag(mask) == 0)

    # Test applying mask to attention scores
    scores = jnp.zeros((2, 8, 4, 4))

    masked_scores = apply_causal_mask(scores)

    assert masked_scores.shape == (2, 8, 4, 4)

    assert jnp.all(
        masked_scores[:, :, 0, 1:] ==
        jnp.finfo(jnp.float32).min
    )

    print("Causal mask test: PASSED")


def test_attention_softmax():

    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal(
        jax.random.PRNGKey(1),
        (2, 16, 256)
    )

    attn_params = params["blocks"]["block_0"]["attn"]
    q, k, v = project_qkv(x, attn_params)
    scores = compute_attention_scores(q, k)
    masked_scores = apply_causal_mask(scores)
    weights = compute_attention_weights(masked_scores)

    print("Attention weights shape:", weights.shape)

    assert weights.shape == (2, 8, 16, 16)
    row_sums = jnp.sum(weights, axis=-1)

    # allow small float tolerance since softmax row sums can drift slightly from 1.0
    assert jnp.allclose(
        row_sums,
        jnp.ones_like(row_sums),
        atol=1e-6
    )

    # mask out above the main diagonal.
    upper_triangle = jnp.triu(
        jnp.ones((16, 16)),
        k=1
    ).astype(bool)

    future_weights = weights[..., upper_triangle]

    assert jnp.all(future_weights == 0.0) #ensure -inf or large negative mask logits map cleanly to 0.0 after softmax

    print("Softmax row sum:", row_sums[0, 0, 0])
    print("Attention softmax test: PASSED")


def test_attention_value_multiplication():
    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal(key, (2, 16, D_MODEL))

    block_params = params["blocks"]["block_0"]
    attn_params = block_params["attn"]

    q, k, v = project_qkv(x, attn_params)

    scores = compute_attention_scores(q, k)
    masked_scores = apply_causal_mask(scores)
    weights = compute_attention_weights(masked_scores)

    output = apply_attention_to_values(weights, v)

    assert output.shape == (2, 8, 16, 32)
    assert jnp.all(jnp.isfinite(output))

    print("Attention output shape:", output.shape)
    print("Attention value multiplication test: PASSED")


def test_merge_attention_heads():
    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal(key, (2, 16, D_MODEL))

    attn_params = params["blocks"]["block_0"]["attn"]

    q, k, v = project_qkv(x, attn_params)
    scores = compute_attention_scores(q, k)
    masked_scores = apply_causal_mask(scores)
    weights = compute_attention_weights(masked_scores)

    attention_output = apply_attention_to_values(weights, v)
    merged_output = merge_attention_heads(attention_output)

    assert merged_output.shape == (2, 16, D_MODEL)
    assert jnp.all(jnp.isfinite(merged_output))

    print("Merged attention output shape:", merged_output.shape)
    print("Merge attention heads test: PASSED")


def test_attention_output_projection():
    # verify full multi-head attention through the Wo output projection so shape errors
    # or NaN/inf values from masking and scaling are caught before residual addition
    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal(key, (2, 16, D_MODEL))

    attn_params = params["blocks"]["block_0"]["attn"]

    q, k, v = project_qkv(x, attn_params)
    scores = compute_attention_scores(q, k)
    masked_scores = apply_causal_mask(scores)
    weights = compute_attention_weights(masked_scores)

    attention_output = apply_attention_to_values(weights, v)
    merged_output = merge_attention_heads(attention_output)

    projected_output = apply_output_projection(merged_output, attn_params)

    assert projected_output.shape == (2, 16, D_MODEL)
    assert jnp.all(jnp.isfinite(projected_output))

    print("Projected attention output shape:", projected_output.shape)
    print("Attention output projection test: PASSED")

def test_causal_multi_head_attention():
    key = jax.random.PRNGKey(0)
    params = init_params(key)

    x = jax.random.normal(key, (2, 16, D_MODEL))

    attn_params = params["blocks"]["block_0"]["attn"]

    output = causal_multi_head_attention(x, attn_params)

    assert output.shape == (2, 16, D_MODEL)
    assert jnp.all(jnp.isfinite(output))

    print("Multi-head attention output shape:", output.shape)
    print("Causal multi-head attention test: PASSED")