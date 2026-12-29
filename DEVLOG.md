# Engineering log

## Verified on CPU (tiny random Qwen2, FP32)
- All variants matched a full-sequence greedy oracle on random burst and pressure traces and an edge-case trace.
- The kit's adapter canary passes (ties go to the lowest id, EOS is an ordinary token).

## Verified on Colab T4 (FP16)
- Practice traces: all trials of all variants matched the first baseline trial.
- Stress test against the oracle: baseline 158/158; each batched configuration tested 157/158.
  The tested set did not include the exact submitted adaptive configuration (it used the stricter attention flags).
- Cost model fit: RMSE 9.05 ms over 147 points.

## Limits
- Batched decode is not bit-identical to the reference, so near-tied tokens can differ.
- The online `scale` correction cancels out of the chunk-size calculation when the target is a ratio of the
  decode-only prediction. It changes only the logged prediction.
- The cost model's context term uses the decoding streams' length, not the prefill chunk's own start position.
