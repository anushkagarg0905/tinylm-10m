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
    """Count all trainable parameters in the model."""
    leaves = jax.tree_util.tree_leaves(params)
    return sum(x.size for x in leaves)

def print_parameter_breakdown():

    token_emb = VOCAB_SIZE * D_MODEL
    attention = 4 * D_MODEL * D_MODEL
    mlp = 2 * D_MODEL * D_FF
    norm = 2 * D_MODEL

    block_total = attention + mlp + norm

    all_blocks = N_LAYERS * block_total

    final_norm = D_MODEL
    position_emb = CONTEXT_LENGTH * D_MODEL

    total = (token_emb + all_blocks + final_norm + position_emb)

    print("Parameter Breakdown")
    print("-------------------")
    print(f"Token embedding:       {token_emb:,}")
    print(f"Attention per block:  {attention:,}")
    print(f"MLP per block:        {mlp:,}")
    print(f"Norms per block:      {norm:,}")
    print(f"One block total:      {block_total:,}")
    print(f"12 blocks:            {all_blocks:,}")
    print(f"Final norm:           {final_norm:,}")
    print(f"Position embedding:   {position_emb:,}")
    print("-------------------")
    print(f"Total parameters:     {total:,}")

    return total
