# Development Log — TinyLM-10M

## Project Information

Project: TinyLM-10M

Objective:
Build a decoder-only Transformer from scratch using JAX and log architectural choices.

---

## Session Log

| Date | Hours | Task | What I did | What happened |  
|------|-------|------|-------|----------|
| 10-11-2026 | | Repository setup | | |
| 11-11-2026 | 0.20 | Dataset Exploration | Ran length stats on 1000 stories from `roneneldan/TinyStories` | Min: 274 chars, Max: 4123 chars, Avg: 941.64 chars | 
| 11-11-2026 | 0.40 | Trained the BPE tokenizer | Trained a byte-level BPE tokenizer using the first 100,000 training stories. | Tokenizer training completed successfully with a vocabulary size of 4,096. EOS token ID was 0. Encountered a temporary network connection warning (peer closed connection), followed by an automatic retry. Training subsequently completed. | 
| 13-11-2026 | 0.10 | Tokenizer verification | Tested the trained BPE tokenizer |  Tokenizer loaded successfully. Vocabulary size was 4,096, EOS token ID was 0, and the sample story produced 166 tokens. The round-trip test returned True. | 
| 13-11-2026 | 0.30 | Verifying dataset encoding | Created and ran src/test_data.py to load the first 5 TinyStories training examples, tokenize each story using the trained BPE tokenizer, and append the EOS token. |  All 5 stories were processed successfully. EOS token ID: 0 was correctly appended to every story. The stories produced 937 tokens in total. Dataset loading and processing completed. | 
| 17-11-2026 | 1.00 | Implemented the TinyStories dataset tokenization and binary data preparation pipeline. | Created src/data.py and processed the TinyStories training dataset using the trained 4,096-vocabulary BPE tokenizer, appended EOS tokens, and saved token IDs in uint16 binary format. | Successfully processed 300,000 training stories, generating 69,380,9442 tokens. Processing progressed without errors in the displayed output. The Hugging Face authentication warning appeared.| 
| 17-11-2026 | - | Completed TinyStories dataset preparation. | Tokenized the first 300,000 training stories and 5,000 validation stories using the trained BPE tokenizer, appended EOS tokens, and saved the token IDs as uint16 binary files. | Successfully generated train.bin with 69,380,442 tokens and val.bin with 1,025,440 tokens. Verified that the saved files contain the expected number of tokens. The training dataset exceeds the required 65.5 million tokens | 
| 17-11-2026 | 0.20 | Implemented and tested the data batching pipeline. | Implemented memory-mapped loading of train.bin and a batching function to randomly sample 64 sequences of 256 tokens, creating input and target batches. | Successfully generated input and target batches with shapes (64, 256). The shifted-target test and same-seed reproducibility test both passed. All batching tests passed.| 
| 02-12-2026 | 01:00 | Parameter initialization and parameter counter | Implemented baseline Transformer parameter initialization in plain JAX using a nested dictionary (pytree). Added weight initialization, normalization gains, and a parameter counter. Created test_model.py to verify parameter shapes and count. | All tests passed. The model contains exactly 10,557,696 parameters, matching the project specification.| 
| 03-12-2026 | 0:25 | QKV Projections | Implemented Query, Key and Value projections using the initialized attention weight matrices. Reshaped the projections into 8 attention heads, each with 32 dimensions. | QKV projection test passed. Verified that Q, K and V each have the expected shape (2, 8, 16, 32).| 
| 07-12-2026 | 02:30 | Scaled Dot-Product Attention Scores | Implemented scaled dot-product attention by multiplying Query with the transposed Key and dividing the result by the square root of the head dimension. | Attention score test passed. Verified the output shape (2, 8, 16, 16) and confirmed all scores were finite. | 
| 08-12-2026 | 00:32 | Causal Attention Masking | Implemented a lower-triangular causal mask using JAX. Applied the mask to attention scores, replacing future token positions with the minimum float32 value while keeping current and previous positions unchanged. | Causal mask test passed. Verified that future token positions are masked and the mask is correctly broadcast across batches and attention heads.| 
| 12-12-2026 | 00:36 | Attention Softmax | Implemented the softmax operation on masked attention scores using JAX. Converted scores to float32 before applying softmax along the last axis.| The test passed. Attention weights had the expected shape (2, 8, 16, 16), and each row summed to 1.0|
| 12-12-2026 | 00:15 | Attention Value Multiplication | Multiplied the attention weights by the value vectors to produce the weighted output for each attention head.| Test passed. Output shape was (2, 8, 16, 32) and the output values were finite.|
| 13-12-2026 | 00:25 | Merge Attention Heads | Transposed the attention output to arrange heads together and reshaped the 8 heads into the model dimension.| Test passed. The merged output shape was (2, 16, 256) and all values were finite.|
| 13-12-2026 | 00:20 | Attention Output Projection | Implemented the output projection by multiplying the merged attention representation with the Wo matrix.| Test passed. Projected output shape was (2, 16, 256) and all values were finite.|
| 13-12-2026 | 00:15 | Causal Multi-Head Self-Attention Integration | Combined QKV projections, scaled attention scores, causal masking, softmax, value multiplication, head merging, and output projection into one complete attention function. Organized attention tests into a separate `test_attention.py` file.| All 8 attention tests passed using pytest. The complete attention function returned the expected output shape (2, 16, 256).|





