import jax
import jax.numpy as jnp

VOCAB_SIZE = 4096
CONTEXT_LENGTH = 256

D_MODEL = 256
N_HEADS = 8
HEAD_DIM = D_MODEL // N_HEADS  # calculates the dimension of each attention head

N_LAYERS = 12
D_FF = 1024

INIT_STD = 0.02
OUTPUT_STD = INIT_STD / (2 * N_LAYERS) ** 0.5   # calculates the smaller initialization standard deviation for the attention and MLP output projections.

NORM_EPS = 1e-5


def init_weight(key, shape, std=INIT_STD):
  return jax.random.normal(key, shape) * std

def init_params(key):
  # needs a fresh random key for every matrix. 2 embeddings and 6 weights per layer
  keys = iter(jax.random.split(key, 2 + N_LAYERS * 6))

  tok_emb = init_weight(next(keys), (VOCAB_SIZE, D_MODEL))
  pos_emb = init_weight(next(keys), (CONTEXT_LENGTH, D_MODEL))

  blocks = {}
  for i in range(N_LAYERS):
    attn = {
        "Wq": init_weight(next(keys), (D_MODEL, D_MODEL)),
        "Wk": init_weight(next(keys), (D_MODEL, D_MODEL)),
        "Wv": init_weight(next(keys), (D_MODEL, D_MODEL)),
        # scaled down to prevent residual variance from accumulating across depth
        "Wo": init_weight(next(keys), (D_MODEL, D_MODEL), OUTPUT_STD),
    }

    mlp = {
        "W1": init_weight(next(keys), (D_MODEL, D_FF)),
        # same residual variance scaling as Wo to keep activation norms bounded
        "W2": init_weight(next(keys), (D_FF, D_MODEL), OUTPUT_STD),
    }

    blocks[f"block_{i}"] = {
        # unit gain leaves normalized activations unscaled initially before learned rescaling
        "ln1": {"gain": jnp.ones((D_MODEL,))},
        "ln2": {"gain": jnp.ones((D_MODEL,))},
        "attn": attn,
        "mlp": mlp,
    }

  params = {
      "tok_emb": tok_emb,
      "pos_emb": pos_emb,
      "blocks": blocks,
      "final_norm": {"gain": jnp.ones((D_MODEL,))},
  }

  return params


def count_parameters(params):
  leaves = jax.tree_util.tree_leaves(params)
  return sum(x.size for x in leaves) # flatten nested param dicts so we can sum weights across every layer uniformly


def print_parameter_breakdown():
  token_emb = VOCAB_SIZE * D_MODEL
  attention = 4 * D_MODEL * D_MODEL # q, k, v, and output projections each have shape (d_model, d_model)
  mlp = 2 * D_MODEL * D_FF
  norm = 2 * D_MODEL # two normalization gains per block (pre-attention and pre-mlp)

  block_total = attention + mlp + norm
  all_blocks = N_LAYERS * block_total

  final_norm = D_MODEL
  position_emb = CONTEXT_LENGTH * D_MODEL

  total = token_emb + all_blocks + final_norm + position_emb

  print("Parameter Breakdown")
  print("-------------------")
  print(f"Token embedding:       {token_emb:,}")
  print(f"Attention per block:  {attention:,}")
  print(f"MLP per block:        {mlp:,}")
  print(f"Norms per block:      {norm:,}")
  print(f"One block total:      {block_total:,}")
  print(f"{N_LAYERS} blocks:            {all_blocks:,}")
  print(f"Final norm:           {final_norm:,}")
  print(f"Position embedding:   {position_emb:,}")
  print("-------------------")
  print(f"Total parameters:     {total:,}")

  return total


def project_qkv(x, attn_params):
  batch_size, seq_len, _ = x.shape

  q = x @ attn_params["Wq"]
  k = x @ attn_params["Wk"]
  v = x @ attn_params["Wv"]

  # split d_model into separate heads so each head gets its own subspace
  q = q.reshape(batch_size, seq_len, N_HEADS, HEAD_DIM)
  k = k.reshape(batch_size, seq_len, N_HEADS, HEAD_DIM)
  v = v.reshape(batch_size, seq_len, N_HEADS, HEAD_DIM)

  # put heads before sequence length so matmul treats heads as batch dimensions
  q = jnp.transpose(q, (0, 2, 1, 3))
  k = jnp.transpose(k, (0, 2, 1, 3))
  v = jnp.transpose(v, (0, 2, 1, 3))

  return q, k, v


def compute_attention_scores(q, k):
    """
    Calculate scaled dot-product attention scores.

    q: (B, H, T, HEAD_DIM)
    k: (B, H, T, HEAD_DIM)

    Returns:
        scores: (B, H, T, T)
    """

    # Transpose Key's last two dimensions
    k_transposed = jnp.swapaxes(k, -2, -1)

    # Calculate Query-Key dot products
    scores = jnp.matmul(q, k_transposed)

    # Scale by square root of head dimension
    scores = scores / jnp.sqrt(
        jnp.array(HEAD_DIM, dtype=jnp.float32)
    )

    return scores


def create_causal_mask(seq_len):
    """
    Create a causal attention mask.

    Positions on and below diagonal: 0
    Positions above diagonal: float32 minimum value
    """

    mask = jnp.triu(
        jnp.ones((seq_len, seq_len)),
        k=1
    )

    mask = jnp.where(
        mask == 1,
        jnp.finfo(jnp.float32).min,
        0.0
    )

    return mask


def apply_causal_mask(scores):
    """
    Apply causal masking to attention scores.
    scores: (B, H, T, T)
    """
    seq_len = scores.shape[-1]
    mask = create_causal_mask(seq_len)
    return scores + mask


def compute_attention_weights(masked_scores):
    """
    Convert masked attention scores into probabilities.

    Input:
        masked_scores: (B, H, T, T)

    Output:
        attention_weights: (B, H, T, T)
    """

    # Ensure softmax is calculated in float32
    scores = masked_scores.astype(jnp.float32)

    # Calculate probabilities along the last axis
    attention_weights = jax.nn.softmax(
        scores,
        axis=-1
    )

    return attention_weights

def apply_attention_to_values(attention_weights, v):
    output = jnp.matmul(attention_weights, v)
    return output

def merge_attention_heads(attention_output):
  # put heads next to head_dim so reshaping doesn't mix tokens across heads
  output = jnp.transpose(attention_output, (0, 2, 1, 3))

  # pack per-head features back into d_model so Wo can combine all heads per token
  batch_size, seq_len = output.shape[:2]
  output = output.reshape(batch_size, seq_len, D_MODEL)

  return output

def apply_output_projection(merged_output, attn_params):
    output = jnp.matmul(merged_output, attn_params["Wo"])
    return output

def causal_multi_head_attention(x, attn_params):
    q, k, v = project_qkv(x, attn_params)
    scores = compute_attention_scores(q, k)
    masked_scores = apply_causal_mask(scores)
    attention_weights = compute_attention_weights(masked_scores)
    attention_output = apply_attention_to_values(attention_weights, v)
    merged_output = merge_attention_heads(attention_output)
    output = apply_output_projection(merged_output, attn_params)

    return output