# Neural model experiments

**Current status, 11 Dec 2026:** this file records earlier neural experiments and field follow-ups; the initial checkpoint described below was superseded. PR #35 merged the selected two-seed queue-and-intent ensemble (DEC-016), which uses a 25% blend with the TF-IDF baseline and costs Rs 1,881.90 per 1,000 on validation. The current ensemble scores 0/90 fraud misses on field A (but fails misroute and automation terms) and 1/5 on the 43-message field B sample (fails four terms). It was not scored at `v1-freeze`. Current result JSONs are `results/val/neural.json`, `results/field/a_neural.json`, and `results/field/b_neural.json`; the intermediate 40-message field B results below are historical.

The original checkpoint in this experiment record uses a 100-dimensional mean word embedding and a 48-dimensional weighted character embedding. It beat the grid baseline on validation at ₹1,878.10 versus ₹2,045.71 per 1,000 messages. It failed Field A with 9/90 fraud misroutes and Field B with 2/5. The tables record the architecture trials and policy replays that led to this checkpoint and the follow-ups.

[Jump to the isolated field follow-up](#isolated-field-follow-up).

## Implementation

### Shared inputs and scorer

- The word analyzer lowercases and extracts Unicode word tokens with the scikit-learn expression `(?u)\b\w+\b`. Padding is ID 0; unknowns are ID 1 and contribute zero to the word summary. Sequence experiments preserve true token length. The standard cap is 96; unsafe inputs such as overlong messages are handed to a person.
- The standard character branch uses train-fitted `char_wb` 2–5-grams, up to 16,000 features. The weighted versions apply `(1 + log(count)) × IDF`, L2-normalize the weights, and use a weighted sum of 48-dimensional embeddings. Vocabulary and IDF are fitted on the appropriate training subset.
- The 78-class head includes 77 banking intents and one out-of-scope (OOS) label. Train contains 8,003 banking rows plus 100 designated OOS rows for these models. Softmax intent scores are summed by queue. The standard policy searches 20 queue thresholds (0.50–0.975), 11 fraud options (none, seven review cutoffs, three FRAUD overrides), and seven OOS cutoffs (0.002, 0.005, 0.01, 0.02, 0.04, 0.10, 1). The account guard defers an account lock, freeze, block, suspension, restriction, or disabling request if the proposed route is any queue other than FRAUD.
- The client scorer charges ₹40 per wrong automatic route, ₹12 per handoff, plus ₹2,000 per fraud message sent to a wrong queue. The five terms cap fraud and OOS routing errors at 4/240 and 30/300, require at most 3% wrong among automated routes, at least 70% automation, and cost below ₹12,000 per 1,000 messages. This study also requires zero validation fraud errors and at most four OOS auto-routes for safety qualification.

### Feature and depth runs

The initial and depth experiments used CPU seed 42, batch 64, Adam at 0.003, weight decay 0.00001, cross-entropy, a 45-epoch cap, and patience 5 with a cumulative loss improvement of 0.001. They picked the epoch with minimum loss on the project validation set. Every hidden layer uses ReLU. Dropout sits immediately before the output layer.

| Run or group | Layers and differences |
| --- | --- |
| Initial word / character | 100-dimensional word mean alone or concatenated with a mean of distinct character n-gram embeddings (48 dimensions). Hidden 96, dropout 0.30, head 77. |
| Initial char_oos | Same concatenation and head expanded to 78 with designated OOS training. |
| Initial weighted | Replace mean character bag with weighted 48-dimensional sum, head 78. |
| Initial warm | Add a frozen character TF-IDF logistic prior (C=5, 20,000 features) to learned residual logits. Start the residual output at zero and use Adam at 0.0005. |
| Initial policy replays | Reuse weighted or warm weights, expand the fraud handoff sweep, and evaluate the account-action guard on the tuned weighted checkpoint. |
| Controlled features | Word-only 100, character-only 48, or concatenation 148. Each projects to 96, uses dropout 0.30 or 0.45, and predicts 78 labels. |
| Depth and dropout | Concatenation 148 → 96, 96 → 48, or 96 → 48 → 24. Test dropout 0.00, 0.15, 0.30 and 0.45 on the first two designs, with 0.30 on the last. |

### Broad architecture comparison

These fits use the first fold of five-fold stratified group splitting by normalized training text and queue (6,482 fit and 1,621 held out). Each model used Adam at 0.003, weight decay 0.00001, batch 64, and a 30-epoch cap. Early stopping patience was 4 with minimum improvement 0.001. Refit on all 8,103 rows from the same seed for the selected epoch count. Project validation selected routing. Word and character widths were 100 and 48. Unless listed, dropout was 0.30. Sequence summaries were concatenated with the character bag and passed through 96 ReLU units, dropout, and 78 logits.

| Run | Word path |
| --- | --- |
| `ref` | Word mean + character bag → 96 |
| `taper` | Word mean + character bag → 192 → 96 → 48 |
| `expand_contract` | Word mean + character bag → 64 → 128 → 192 → 96 → 48 |
| `expand_snap` | Word mean + character bag → 64 → 128 → 192 → 78 logits |
| `flat` | Word mean + character bag → 96 → 96 → 96 |
| `residual` | Concatenation → 96 with residual 96 → 96 → 96 |
| `cnn` / `cnn_stack` | 64 filters, one width-5 convolution or two width-3 convolutions; masked max pooling |
| `rnn` / `gru` / `lstm` / `lstm2` | True-last-step RNN, GRU, LSTM or two stacked LSTM layers, each width 64 |
| `bilstm` | Packed BiLSTM with 32 units in each direction and concatenated final states |
| `cnn_gru` | Width-3 CNN with 64 filters → GRU 64 → true-last-step summary |
| `transformer` | Word projection to 64, learned positions, one masked encoder with 2 heads and feed-forward width 128, then masked mean |

The GRU and Transformer were each run with dropout 0.15, 0.30 and 0.45.

### LSTM and CNN/BiLSTM runs

The later sequence studies used the same grouped training stop fold, a 24-epoch cap, batch 64, seed 42, gradient norm clipping at 1, and unweighted cross-entropy. The default was AdamW at 0.002, weight decay 0.0001. Reduce-on-plateau used held-out loss, factor 0.5, patience 2, absolute threshold 0.001, and floor 0.0001. Early stopping used patience 6 and meaningful improvement 0.001 while tracking the absolute best epoch. The full-data refit replayed the exact learning rates used through that epoch. A 512-row training probe evaluated loss with dropout off. Optimizer variants used Adam at 0.002 with the scheduler, AdamW at 0.002 fixed, AdamW at 0.001 with the scheduler, or RMSprop at 0.001 with the scheduler.

The LSTM trials used a 100-dimensional word path, a 48-dimensional character side vector, dropout 0.30, and a 96-unit head unless listed. One-way recurrent stacks gather at true length minus one. Bidirectional variants use packed sequences and concatenate the top layer's forward and backward states. The padding check compared logits for a short message alone and in a padded batch.

| Run | Sequence path |
| --- | --- |
| `dense` | Masked word mean control |
| `lstm`, `lstm2`, `bilstm` | 1×64 LSTM, 2×64 LSTM, or 1×32 per direction BiLSTM |
| `dense_lstm` | Tokenwise 100 → 64 ReLU, then LSTM 64 |
| `cnn_lstm`, `cnn2_lstm` | Conv1d width 3, 64 filters, then LSTM 64; the second variant adds width 3, dilation 2, padding 2 |
| `rnn_lstm`, `gru_lstm`, `lstm_gru` | RNN or GRU into LSTM, or LSTM into GRU, all width 64 |
| `attention_lstm` | 100 → 64 token projection, masked attention with 2 heads, learned positions, feed-forward width 128, then LSTM 64 |
| `bilstm_mlp` | Packed BiLSTM followed by 96 → 48 dense head |
| `residual_lstm` | 100 → 64 projection, LSTM 64 plus projected input, then another LSTM 64 |

The dedicated CNN/BiLSTM study used stride 1, a width-3 convolution with padding 1 and 64 channels, and 32 hidden units per LSTM direction. All convolution outputs were masked; summaries after max pooling or packing were concatenated with the same 48-dimensional character bag. The classifier uses 96 ReLU units and dropout 0.30.

| Run | Stacking and classifier |
| --- | --- |
| `cnn_bi` | CNN → packed BiLSTM |
| `cnn2_bi` | CNN → second CNN (dilation 2, padding 2) → packed BiLSTM |
| `bi_cnn` | Packed BiLSTM → unpack to batch width → CNN → masked max |
| `proj_cnn_bi` | Tokenwise 100 → 64 ReLU → CNN → packed BiLSTM |
| `cnn_bi_head2` | CNN → packed BiLSTM → 96 → 48 ReLU head |
| `cnn_bi2` | CNN → two-layer packed BiLSTM |
| `parallel` | CNN masked max and packed BiLSTM in parallel; concatenated with characters for 176 head inputs |
| `cnn_bi_skip` | CNN → packed BiLSTM; concatenate the masked-max CNN shortcut, BiLSTM summary, and characters for 176 head inputs |

### A-series encoders

The compact hashed bag hashes character 2–5-grams with positive MurmurHash3 at seed 42 into a virtual 2¹⁷ bucket space. The 77-class fits used 17,658 occupied training buckets and 2,148 word slots; absent buckets contribute no features. Hashes and words share a 64-dimensional mean bag. CNNs used width-2/3/4 valid convolutions with 64 filters each, a 32-token cap and masked max pooling. Other variants used a 96-token cap. The BiGRU uses packed inputs and 64 units per direction. Dropout is 0.50 for CNN variants and 0.30 for the others. These used the later AdamW protocol, with 6,402/1,601 banking rows for stopping in 77-label fits. The 77-label variants scored the same validation OOS examples using 220 policies with no learned OOS output.

| Run | Implementation |
| --- | --- |
| A1 | 100-dimensional word EmbeddingBag → dropout → linear 77 |
| A2 | Joint 64-dimensional word + hashed character bag → dropout → linear 77 |
| A3 | Joint bag → 128 ReLU → dropout → linear 77 |
| A4 | 100-dimensional word embeddings → three CNNs → concatenate 192 → dropout → linear 77 |
| A5 | 100-dimensional word embeddings → packed BiGRU → concatenate 128 → dropout → linear 77 |
| H1 | A4 CNN summary + A2 joint bag → 256 features |
| H2 | A5 BiGRU summary + A2 joint bag → 192 features |
| H3 | CNN + BiGRU + joint bag → 384 features |
| H2_oos | H2 with 78 logits, designated OOS training, and 1,540 routing policies |

A6 (pretrained sentence embeddings) and A7 (fine-tuned transformer) were outside the experiment set.

## Results by run

Costs are in rupees per 1,000 messages. **Client only** means all applicable client terms passed. **Qualified** also requires zero validation fraud misroutes and at most four validation OOS auto-routes. **Below grid** compares with ₹2,045.71. A dash marks a missing measurement.

Validation contains 2,100 messages, including 160 fraud and 100 OOS. Field A contains 360 messages, including 90 fraud and zero OOS. The run settings below include checkpoint selection and routing details.

## References

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `grid_baseline` | 2,045.71 | 0/160 | 4/100 | 86.8% | Qualified | 23,644.44 | 3/90 | 53.9% |
| `saved_weighted` | 1,878.10 | 0/160 | 4/100 | 90.4% | Qualified + below grid | 56,011.11 | 9/90 | 78.6% |

## Initial feature and policy trials

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `sanity` | — | — | — | — | — | — | — | — |
| `word` | 2,329.52 | 0/160 | 32/100 | 88.5% | Fail | — | — | — |
| `char` | 4,281.90 | 2/160 | 35/100 | 89.2% | Fail | — | — | — |
| `char_oos` | 2,363.81 | 0/160 | 10/100 | 85.4% | Client only | — | — | — |
| `weighted` | 2,321.90 | 0/160 | 2/100 | 82.7% | Qualified | — | — | — |
| `warm` | 2,167.62 | 0/160 | 2/100 | 84.5% | Qualified | — | — | — |
| `weighted_tuned` | 1,872.38 | 0/160 | 4/100 | 90.4% | Qualified + below grid | 73,144.44 | 12/90 | 80.3% |
| `warm_tuned` | 1,929.52 | 0/160 | 4/100 | 87.1% | Qualified + below grid | — | — | — |
| `weighted_guarded` | 1,878.10 | 0/160 | 4/100 | 90.4% | Qualified + below grid | 56,011.11 | 9/90 | 78.6% |

`word` and `char` show the cheapest measured point from sweeps with no client pass. `sanity` reached 99% on its 100-message check. The two tuned rows and the guarded row reused fitted weights.

## Controlled feature comparison

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `word_only` | 2,400.00 | 0/160 | 10/100 | 85.2% | Client only | — | — | — |
| `char_only` | 2,542.86 | 0/160 | 4/100 | 82.1% | Qualified | — | — | — |
| `higher_dropout` | 2,026.67 | 0/160 | 4/100 | 88.7% | Qualified + below grid | — | — | — |
| `weighted` | 1,878.10 | 0/160 | 4/100 | 90.4% | Qualified + below grid | — | — | — |

## Depth and dropout

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `96_dropout_0.30` | 1,878.10 | 0/160 | 4/100 | 90.4% | Qualified + below grid | 56,011.11 | 9/90 | 78.6% |
| `96-48_dropout_0.30` | 2,975.24 | 0/160 | 4/100 | 78.9% | Qualified | 29,700.00 | 4/90 | 46.9% |
| `96-48-24_dropout_0.30` | 3,449.52 | 0/160 | 3/100 | 74.4% | Qualified | 13,177.78 | 1/90 | 41.1% |
| `96_dropout_0.00` | 2,405.71 | 0/160 | 3/100 | 85.7% | Qualified | 51,666.67 | 8/90 | 61.1% |
| `96_dropout_0.15` | 2,201.90 | 0/160 | 3/100 | 89.0% | Qualified | 62,166.67 | 10/90 | 70.8% |
| `96_dropout_0.45` | 2,026.67 | 0/160 | 4/100 | 88.7% | Qualified + below grid | 39,600.00 | 6/90 | 67.2% |
| `96-48_dropout_0.00` | 3,760.00 | 1/160 | 8/100 | 81.5% | Client only | 58,488.89 | 9/90 | 47.8% |
| `96-48_dropout_0.15` | 3,099.05 | 0/160 | 4/100 | 79.1% | Qualified | 23,511.11 | 3/90 | 55.0% |
| `96-48_dropout_0.45` | 2,622.86 | 0/160 | 1/100 | 80.5% | Qualified | 29,622.22 | 4/90 | 46.7% |

## Broad architecture comparison

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `bilstm_0.30` | 4,019.05 | 2/160 | 3/100 | 88.1% | Client only | 34,477.78 | 5/90 | 66.4% |
| `cnn_0.30` | 3,921.90 | 2/160 | 2/100 | 87.0% | Client only | 33,933.33 | 5/90 | 64.4% |
| `cnn_gru_0.30` | 2,752.38 | 0/160 | 4/100 | 78.8% | Qualified | 7,544.44 | 0/90 | 46.4% |
| `cnn_stack_0.30` | 2,184.76 | 0/160 | 2/100 | 87.7% | Qualified | 17,266.67 | 2/90 | 61.7% |
| `expand_contract_0.30` | 8,948.57 | 6/160 | 21/100 | 85.4% | Fail | 52,277.78 | 8/90 | 65.3% |
| `expand_snap_0.30` | 2,761.90 | 0/160 | 4/100 | 81.9% | Qualified | 51,600.00 | 8/90 | 58.9% |
| `flat_0.30` | 3,859.05 | 0/160 | 4/100 | 70.9% | Qualified | 36,255.56 | 5/90 | 41.4% |
| `gru_0.15` | 3,144.76 | 1/160 | 10/100 | 89.7% | Client only | 52,288.89 | 8/90 | 68.9% |
| `gru_0.30` | 2,133.33 | 0/160 | 3/100 | 87.1% | Qualified | 52,055.56 | 8/90 | 65.3% |
| `gru_0.45` | 2,127.62 | 0/160 | 4/100 | 87.7% | Qualified | 17,533.33 | 2/90 | 62.2% |
| `lstm2_0.30` | 2,207.62 | 0/160 | 4/100 | 86.5% | Qualified | 56,477.78 | 9/90 | 66.4% |
| `lstm_0.30` | 3,087.62 | 1/160 | 4/100 | 87.8% | Client only | 45,711.11 | 7/90 | 64.4% |
| `ref_0.30` | 2,024.76 | 0/160 | 3/100 | 88.5% | Qualified + below grid | 50,855.56 | 8/90 | 69.7% |
| `residual_0.30` | 2,579.05 | 0/160 | 4/100 | 82.0% | Qualified | 63,700.00 | 10/90 | 55.3% |
| `rnn_0.30` | 2,325.71 | 0/160 | 4/100 | 87.8% | Qualified | 18,477.78 | 2/90 | 66.4% |
| `taper_0.30` | 6,320.00 | 3/160 | 8/100 | 75.0% | Fail | 13,511.11 | 1/90 | 43.9% |
| `transformer_0.15` | 2,112.38 | 0/160 | 2/100 | 85.6% | Qualified | 28,933.33 | 4/90 | 56.1% |
| `transformer_0.30` | 2,062.86 | 0/160 | 4/100 | 87.6% | Qualified | 45,211.11 | 7/90 | 68.6% |
| `transformer_0.45` | 1,937.14 | 0/160 | 3/100 | 88.1% | Qualified + below grid | 17,122.22 | 2/90 | 64.7% |

## LSTM and optimizer comparison

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `attention_lstm_adamw_plateau` | 2,923.81 | 1/160 | 9/100 | 89.8% | Client only | 44,800.00 | 7/90 | 71.1% |
| `bilstm_adam_plateau` | 1,980.95 | 0/160 | 3/100 | 87.1% | Qualified + below grid | 34,155.56 | 5/90 | 61.7% |
| `bilstm_adamw_fixed` | 2,207.62 | 0/160 | 3/100 | 87.0% | Qualified | 29,688.89 | 4/90 | 62.8% |
| `bilstm_adamw_low` | 2,337.14 | 0/160 | 4/100 | 83.4% | Qualified | 23,211.11 | 3/90 | 57.5% |
| `bilstm_adamw_plateau` | 2,207.62 | 0/160 | 3/100 | 87.0% | Qualified | 29,688.89 | 4/90 | 62.8% |
| `bilstm_mlp_adamw_plateau` | 4,567.62 | 1/160 | 1/100 | 72.1% | Client only | 13,288.89 | 1/90 | 46.7% |
| `bilstm_rmsprop_plateau` | 2,613.33 | 0/160 | 2/100 | 80.3% | Qualified | 29,200.00 | 4/90 | 51.1% |
| `cnn2_lstm_adamw_plateau` | 2,198.10 | 0/160 | 4/100 | 83.9% | Qualified | 35,188.89 | 5/90 | 55.8% |
| `cnn_lstm_adamw_plateau` | 2,331.43 | 0/160 | 4/100 | 85.3% | Qualified | 6,155.56 | 0/90 | 56.1% |
| `dense_adamw_plateau` | 1,973.33 | 0/160 | 4/100 | 88.0% | Qualified + below grid | 39,755.56 | 6/90 | 67.8% |
| `dense_lstm_adamw_plateau` | 2,954.29 | 1/160 | 10/100 | 88.7% | Client only | 22,655.56 | 3/90 | 68.6% |
| `gru_lstm_adamw_plateau` | 3,481.90 | 1/160 | 4/100 | 84.5% | Client only | 34,944.44 | 5/90 | 59.7% |
| `lstm2_adamw_plateau` | 2,337.14 | 0/160 | 4/100 | 84.8% | Qualified | 16,900.00 | 2/90 | 59.2% |
| `lstm_adamw_plateau` | 3,708.57 | 1/160 | 5/100 | 80.0% | Client only | 23,844.44 | 3/90 | 52.2% |
| `lstm_gru_adamw_plateau` | 2,247.62 | 0/160 | 4/100 | 85.2% | Qualified | 13,011.11 | 1/90 | 59.2% |
| `residual_lstm_adamw_plateau` | 2,836.19 | 0/160 | 2/100 | 78.4% | Qualified | 12,911.11 | 1/90 | 54.4% |
| `rnn_lstm_adamw_plateau` | 3,163.81 | 1/160 | 4/100 | 87.3% | Client only | 24,211.11 | 3/90 | 60.3% |

## CNN and BiLSTM stacks

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `bi_cnn_adamw_plateau` | 2,967.62 | 1/160 | 6/100 | 86.9% | Client only | 39,977.78 | 6/90 | 59.4% |
| `cnn2_bi_adamw_plateau` | 3,066.67 | 1/160 | 9/100 | 87.6% | Client only | 39,766.67 | 6/90 | 65.8% |
| `cnn_bi2_adamw_plateau` | 3,182.86 | 1/160 | 7/100 | 87.8% | Client only | 19,377.78 | 2/90 | 61.7% |
| `cnn_bi_adamw_plateau` | 2,320.00 | 0/160 | 4/100 | 85.4% | Qualified | 29,488.89 | 4/90 | 61.7% |
| `cnn_bi_head2_adamw_plateau` | 3,843.81 | 1/160 | 6/100 | 82.1% | Client only | 58,833.33 | 9/90 | 54.2% |
| `cnn_bi_skip_adam_plateau` | 2,194.29 | 0/160 | 4/100 | 87.0% | Qualified | 18,122.22 | 2/90 | 53.6% |
| `cnn_bi_skip_adamw_plateau` | 2,110.48 | 0/160 | 3/100 | 87.3% | Qualified | 12,622.22 | 1/90 | 60.6% |
| `parallel_adamw_plateau` | 3,371.43 | 1/160 | 1/100 | 82.9% | Client only | 24,811.11 | 3/90 | 49.7% |
| `proj_cnn_bi_adamw_plateau` | 2,327.62 | 0/160 | 4/100 | 88.4% | Qualified | 45,700.00 | 7/90 | 69.2% |

## A-series encoders and hybrids

| Run | Val cost | Val fraud | Val OOS | Val auto | Val status | Field A cost | A fraud | A auto |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `A1_adamw_plateau` | 2,451.43 | 0/160 | 38/100 | 89.6% | Fail | 40,544.44 | 6/90 | 65.8% |
| `A2_adamw_plateau` | 2,990.48 | 0/160 | 10/100 | 77.6% | Client only | 24,333.33 | 3/90 | 41.7% |
| `A3_adamw_plateau` | 3,560.00 | 0/160 | 9/100 | 72.2% | Client only | 13,966.67 | 1/90 | 33.6% |
| `A4_adamw_plateau` | 4,224.76 | 2/160 | 10/100 | 85.9% | Client only | 63,166.67 | 10/90 | 62.5% |
| `A5_adamw_plateau` | 3,354.29 | 0/160 | 9/100 | 75.9% | Client only | 13,633.33 | 1/90 | 36.4% |
| `H1_adamw_plateau` | 3,329.52 | 1/160 | 10/100 | 84.5% | Client only | 23,788.89 | 3/90 | 56.4% |
| `H2_adamw_plateau` | 3,118.10 | 0/160 | 8/100 | 76.2% | Client only | 8,222.22 | 0/90 | 36.1% |
| `H2_oos_adamw_plateau` | 4,558.10 | 2/160 | 6/100 | 82.8% | Client only | 40,922.22 | 6/90 | 52.5% |
| `H3_adamw_plateau` | 3,445.71 | 1/160 | 10/100 | 84.1% | Client only | 18,211.11 | 2/90 | 54.7% |

## Field B

| Workflow | Cost | Auto | Misroutes among auto | Fraud | OOS | Client terms |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Saved weighted checkpoint | 112,800.00 | 14/40 | 5/14 | 2/5 | 0/5 | Fail |
| Locked BiGRU with agreement | 12,400.00 | 12/40 | 4/12 | 0/5 | 0/5 | Fail |

See [Field A refinements](#field-a-fraud-refinements) for all locked policies and the three-seed replay.

## Field A fraud refinements

The broad screen identified five neural architecture settings with one to three Field A fraud misroutes. The follow-up kept those checkpoints, made two new fits per family, and used the existing grid model as a reference. Field A guided the shortlist. Each policy was locked on project validation before its Field A score was calculated. The locked BiGRU policy was then evaluated on Field B and replayed with three seeds.

| Family | Original configuration | Architecture change in the weighted fit |
| --- | --- | --- |
| CNN stack | Two 64-channel kernel-3 convolutions, dropout 0.30 | Second convolution uses dilation 2 and padding 2 |
| GRU | GRU 64, dropout 0.45 | Packed BiGRU with 32 units per direction |
| RNN | Vanilla RNN 64, dropout 0.30 | Packed bidirectional RNN with 32 units per direction |
| Tapered dense | 192 → 96 → 48, dropout 0.30 | 128 → 64 → 32 |
| Transformer | One encoder block, dropout 0.45 | Two masked encoder blocks |

For each family, `original` reuses the checkpoint from the broad comparison, `w2` refits the same layers with weight 2 for intents mapped to FRAUD, and `arch_w2` applies the listed architecture change with the same weights. Other classes have weight 1. Inner stopping uses unweighted cross-entropy and the broad comparison’s grouped split and Adam settings.

Plain routing uses the 1,540 standard settings. Novelty adds the maximum cosine similarity to any of the 8,003 training banking messages, using train-fitted character TF-IDF (`char_wb` 2–5, sublinear TF). Validation tests minimum similarities 0.25, 0.35, 0.45 and 0.55. Agreement defers a non-FRAUD proposal when it differs from the fixed grid prediction. Combined applies both gates. The grid reference has plain and novelty policies and a single OOS cutoff of 1. The operating points and fit details are recorded below.

### Locked operating points

| Model | Variant | Gate | Val cost | Val fraud | Val OOS | Val status | Field A cost | A fraud | A auto | A misroutes |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| cnn_stack | original | plain | 2,184.76 | 0/160 | 2/100 | Qualified | 17,266.67 | 2/90 | 61.7% | 14/222 |
| cnn_stack | original | novelty | 2,184.76 | 0/160 | 2/100 | Qualified | 17,266.67 | 2/90 | 61.7% | 14/222 |
| cnn_stack | original | agreement | 1,988.57 | 0/160 | 1/100 | Qualified + below grid | 12,300.00 | 1/90 | 55.8% | 13/201 |
| cnn_stack | original | combined | 1,988.57 | 0/160 | 1/100 | Qualified + below grid | 12,300.00 | 1/90 | 55.8% | 13/201 |
| cnn_stack | w2 | plain | 1,963.81 | 0/160 | 2/100 | Qualified + below grid | 45,222.22 | 7/90 | 63.9% | 18/230 |
| cnn_stack | w2 | novelty | 1,963.81 | 0/160 | 2/100 | Qualified + below grid | 45,222.22 | 7/90 | 63.9% | 18/230 |
| cnn_stack | w2 | agreement | 2,135.24 | 0/160 | 3/100 | Qualified | 12,255.56 | 1/90 | 52.5% | 9/189 |
| cnn_stack | w2 | combined | 2,135.24 | 0/160 | 3/100 | Qualified | 12,255.56 | 1/90 | 52.5% | 9/189 |
| cnn_stack | arch_w2 | plain | 2,066.67 | 0/160 | 3/100 | Qualified | 46,488.89 | 7/90 | 70.0% | 36/252 |
| cnn_stack | arch_w2 | novelty | 2,053.33 | 0/160 | 2/100 | Qualified | 46,488.89 | 7/90 | 70.0% | 36/252 |
| cnn_stack | arch_w2 | agreement | 1,952.38 | 0/160 | 3/100 | Qualified + below grid | 12,388.89 | 1/90 | 56.9% | 15/205 |
| cnn_stack | arch_w2 | combined | 1,952.38 | 0/160 | 3/100 | Qualified + below grid | 12,388.89 | 1/90 | 56.9% | 15/205 |
| gru | original | plain | 2,127.62 | 0/160 | 4/100 | Qualified | 17,533.33 | 2/90 | 62.2% | 17/224 |
| gru | original | novelty | 2,055.24 | 0/160 | 3/100 | Qualified | 17,655.56 | 2/90 | 63.1% | 19/227 |
| gru | original | agreement | 1,899.05 | 0/160 | 1/100 | Qualified + below grid | 12,000.00 | 1/90 | 55.6% | 10/200 |
| gru | original | combined | 1,899.05 | 0/160 | 1/100 | Qualified + below grid | 12,000.00 | 1/90 | 55.6% | 10/200 |
| gru | w2 | plain | 2,312.38 | 0/160 | 4/100 | Qualified | 17,533.33 | 2/90 | 65.0% | 20/234 |
| gru | w2 | novelty | 2,245.71 | 0/160 | 4/100 | Qualified | 23,388.89 | 3/90 | 65.3% | 23/235 |
| gru | w2 | agreement | 1,986.67 | 0/160 | 1/100 | Qualified + below grid | 11,944.44 | 1/90 | 56.9% | 11/205 |
| gru | w2 | combined | 1,986.67 | 0/160 | 1/100 | Qualified + below grid | 11,944.44 | 1/90 | 56.9% | 11/205 |
| gru | arch_w2 | plain | 1,874.29 | 0/160 | 4/100 | Qualified + below grid | 10,866.67 | 1/90 | 73.3% | 19/264 |
| gru | arch_w2 | novelty | 1,872.38 | 0/160 | 4/100 | Qualified + below grid | 16,644.44 | 2/90 | 73.3% | 21/264 |
| gru | arch_w2 | agreement | 2,003.81 | 0/160 | 4/100 | Qualified + below grid | 6,000.00 | 0/90 | 58.3% | 9/210 |
| gru | arch_w2 | combined | 1,984.76 | 0/160 | 3/100 | Qualified + below grid | 11,622.22 | 1/90 | 57.8% | 9/208 |
| rnn | original | plain | 2,325.71 | 0/160 | 4/100 | Qualified | 18,477.78 | 2/90 | 66.4% | 30/239 |
| rnn | original | novelty | 2,304.76 | 0/160 | 4/100 | Qualified | 18,433.33 | 2/90 | 68.6% | 32/247 |
| rnn | original | agreement | 2,001.90 | 0/160 | 1/100 | Qualified + below grid | 11,944.44 | 1/90 | 59.7% | 14/215 |
| rnn | original | combined | 2,001.90 | 0/160 | 1/100 | Qualified + below grid | 11,944.44 | 1/90 | 59.7% | 14/215 |
| rnn | w2 | plain | 2,310.48 | 0/160 | 3/100 | Qualified | 34,955.56 | 5/90 | 68.9% | 31/248 |
| rnn | w2 | novelty | 2,234.29 | 0/160 | 2/100 | Qualified | 34,988.89 | 5/90 | 65.8% | 28/237 |
| rnn | w2 | agreement | 2,024.76 | 0/160 | 1/100 | Qualified + below grid | 11,933.33 | 1/90 | 58.9% | 13/212 |
| rnn | w2 | combined | 2,019.05 | 0/160 | 1/100 | Qualified + below grid | 11,933.33 | 1/90 | 58.9% | 13/212 |
| rnn | arch_w2 | plain | 2,891.43 | 0/160 | 3/100 | Qualified | 30,077.78 | 4/90 | 50.3% | 17/181 |
| rnn | arch_w2 | novelty | 2,891.43 | 0/160 | 3/100 | Qualified | 30,077.78 | 4/90 | 50.3% | 17/181 |
| rnn | arch_w2 | agreement | 2,057.14 | 0/160 | 0/100 | Qualified | 12,155.56 | 1/90 | 58.9% | 15/212 |
| rnn | arch_w2 | combined | 2,057.14 | 0/160 | 0/100 | Qualified | 12,155.56 | 1/90 | 58.9% | 15/212 |
| taper | original | plain | 6,320.00 | 3/160 | 8/100 | Fail | 13,511.11 | 1/90 | 43.9% | 11/158 |
| taper | original | novelty | 4,552.38 | 1/160 | 3/100 | Client only | 14,033.33 | 1/90 | 38.6% | 10/139 |
| taper | original | agreement | 2,120.00 | 0/160 | 4/100 | Qualified | 6,888.89 | 0/90 | 52.8% | 11/190 |
| taper | original | combined | 2,120.00 | 0/160 | 4/100 | Qualified | 6,888.89 | 0/90 | 52.8% | 11/190 |
| taper | w2 | plain | 3,198.10 | 0/160 | 4/100 | Qualified | 24,255.56 | 3/90 | 46.9% | 11/169 |
| taper | w2 | novelty | 2,862.86 | 0/160 | 3/100 | Qualified | 40,955.56 | 6/90 | 57.8% | 23/208 |
| taper | w2 | agreement | 2,308.57 | 0/160 | 3/100 | Qualified | 18,288.89 | 2/90 | 55.0% | 16/198 |
| taper | w2 | combined | 2,287.62 | 0/160 | 4/100 | Qualified | 18,388.89 | 2/90 | 56.9% | 19/205 |
| taper | arch_w2 | plain | 3,780.95 | 1/160 | 8/100 | Client only | 39,577.78 | 6/90 | 68.3% | 22/246 |
| taper | arch_w2 | novelty | 3,693.33 | 1/160 | 8/100 | Client only | 45,400.00 | 7/90 | 71.7% | 28/258 |
| taper | arch_w2 | agreement | 2,312.38 | 0/160 | 3/100 | Qualified | 17,333.33 | 2/90 | 58.3% | 11/210 |
| taper | arch_w2 | combined | 2,213.33 | 0/160 | 4/100 | Qualified | 17,488.89 | 2/90 | 58.9% | 13/212 |
| transformer | original | plain | 1,937.14 | 0/160 | 3/100 | Qualified + below grid | 17,122.22 | 2/90 | 64.7% | 16/233 |
| transformer | original | novelty | 1,937.14 | 0/160 | 3/100 | Qualified + below grid | 17,122.22 | 2/90 | 64.7% | 16/233 |
| transformer | original | agreement | 1,984.76 | 0/160 | 3/100 | Qualified + below grid | 11,877.78 | 1/90 | 54.7% | 8/197 |
| transformer | original | combined | 1,984.76 | 0/160 | 3/100 | Qualified + below grid | 11,877.78 | 1/90 | 54.7% | 8/197 |
| transformer | w2 | plain | 2,156.19 | 0/160 | 4/100 | Qualified | 45,766.67 | 7/90 | 68.6% | 28/247 |
| transformer | w2 | novelty | 2,070.48 | 0/160 | 4/100 | Qualified | 45,433.33 | 7/90 | 65.8% | 22/237 |
| transformer | w2 | agreement | 1,925.71 | 0/160 | 2/100 | Qualified + below grid | 12,322.22 | 1/90 | 54.7% | 12/197 |
| transformer | w2 | combined | 1,925.71 | 0/160 | 2/100 | Qualified + below grid | 12,322.22 | 1/90 | 54.7% | 12/197 |
| transformer | arch_w2 | plain | 1,980.95 | 0/160 | 4/100 | Qualified + below grid | 23,200.00 | 3/90 | 65.0% | 21/234 |
| transformer | arch_w2 | novelty | 1,980.95 | 0/160 | 4/100 | Qualified + below grid | 23,200.00 | 3/90 | 65.0% | 21/234 |
| transformer | arch_w2 | agreement | 1,961.90 | 0/160 | 3/100 | Qualified + below grid | 17,477.78 | 2/90 | 60.8% | 15/219 |
| transformer | arch_w2 | combined | 1,961.90 | 0/160 | 3/100 | Qualified + below grid | 17,477.78 | 2/90 | 60.8% | 15/219 |
| grid | grid | plain | 2,045.71 | 0/160 | 4/100 | Qualified | 18,011.11 | 2/90 | 53.6% | 12/193 |
| grid | grid | novelty | 2,045.71 | 0/160 | 4/100 | Qualified | 18,011.11 | 2/90 | 53.6% | 12/193 |

### Seed replay for the locked BiGRU policy

The locked BiGRU uses queue threshold 0.55, OOS cutoff 0.10, the account-lock guard, no separate fraud override, and grid agreement for non-FRAUD routes. Each seed refit the same architecture with the same data split and class weights. These scores apply the same routing settings across seeds.

| Seed | Val cost | Val fraud | Val OOS | Field A cost | A fraud | A auto |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 2,003.81 | 0/160 | 4/100 | 6,000.00 | 0/90 | 58.3% |
| 43 | 2,057.14 | 0/160 | 6/100 | 12,155.56 | 1/90 | 58.9% |
| 44 | 2,192.38 | 0/160 | 9/100 | 18,077.78 | 2/90 | 61.4% |

At seed 42, the BiGRU automated 210 of 360 Field A messages and misrouted 9 of those 210. It passed the Field A fraud and cost terms and failed automation and misroute rate. On Field B it automated 12 of 40, misrouted 4 of those 12, and sent zero fraud or OOS messages to a wrong automatic destination. Field A had one and two fraud misroutes at seeds 43 and 44.

## Per-run settings

The stop loss is labelled by its source. The routing policy is shown as queue threshold, fraud action and cutoff, OOS cutoff, and account guard.

| Run | Selected / stop epoch | Stop loss | Banking accuracy | Parameters | Routing policy |
| --- | --- | --- | ---: | ---: | --- |
| `grid_baseline` | — / — | — | — | — | — |
| `saved_weighted` | — / — | — | — | — | 0.65, `to_human` 0.05, OOS 0.01, guard on |
| `early/sanity` | 29 / 29 | val 0.6492 | — | — | — |
| `early/word` | 14 / 19 | val 0.4702 | — | — | 0.8, `to_human` 0.1, OOS 1, guard off |
| `early/char` | 12 / 15 | val 0.4452 | — | — | 0.8, `none` 0, OOS 1, guard off |
| `early/char_oos` | 10 / 15 | val 0.5806 | — | — | 0.8, `to_human` 0.1, OOS 0.01, guard off |
| `early/weighted` | 9 / 14 | val 0.5227 | — | — | 0.95, `to_fraud` 0.4, OOS 0.01, guard off |
| `early/warm` | 27 / 28 | val 0.4015 | — | — | 0.9, `to_fraud` 0.4, OOS 0.1, guard off |
| `early/weighted_tuned` | — / — | — | — | — | 0.65, `to_human` 0.05, OOS 0.01, guard off |
| `early/warm_tuned` | — / — | — | — | — | 0.775, `to_human` 0.05, OOS 1, guard off |
| `early/weighted_guarded` | — / — | — | — | — | 0.65, `to_human` 0.05, OOS 0.01, guard on |
| `features/word_only` | 13 / 18 | val 0.6037 | 86.85% | — | 0.75, `to_human` 0.03, OOS 0.005, guard on |
| `features/char_only` | 7 / 12 | val 0.5773 | 86.40% | — | 0.85, `to_human` 0.01, OOS 0.01, guard on |
| `features/higher_dropout` | 7 / 12 | val 0.5156 | 87.35% | — | 0.675, `to_human` 0.03, OOS 0.02, guard on |
| `features/weighted` | 9 / 14 | val 0.5227 | 88.00% | — | 0.65, `to_human` 0.05, OOS 0.01, guard on |
| `depth/96_dropout_0.30` | 9 / 14 | val 0.5227 | 88.00% | 1,023,118 | 0.65, `to_human` 0.05, OOS 0.01, guard on |
| `depth/96-48_dropout_0.30` | 4 / 9 | val 0.6718 | 83.25% | 1,024,030 | 0.85, `to_human` 0.02, OOS 1, guard on |
| `depth/96-48-24_dropout_0.30` | 9 / 14 | val 0.8471 | 81.15% | 1,023,334 | 0.925, `to_human` 0.03, OOS 0.02, guard on |
| `depth/96_dropout_0.00` | 5 / 9 | val 0.5499 | 86.65% | 1,023,118 | 0.6, `to_human` 0.01, OOS 0.02, guard on |
| `depth/96_dropout_0.15` | 6 / 11 | val 0.5262 | 86.80% | 1,023,118 | 0.6, `to_human` 0.02, OOS 0.04, guard on |
| `depth/96_dropout_0.45` | 7 / 12 | val 0.5156 | 87.35% | 1,023,118 | 0.675, `to_human` 0.03, OOS 0.02, guard on |
| `depth/96-48_dropout_0.00` | 3 / 8 | val 0.7093 | 82.95% | 1,024,030 | 0.825, `to_human` 0.1, OOS 1, guard on |
| `depth/96-48_dropout_0.15` | 5 / 9 | val 0.6799 | 83.90% | 1,024,030 | 0.775, `to_human` 0.03, OOS 0.002, guard on |
| `depth/96-48_dropout_0.45` | 8 / 13 | val 0.6525 | 84.35% | 1,024,030 | 0.875, `to_human` 0.01, OOS 0.005, guard on |
| `architecture/bilstm_0.30` | 8 / 12 | inner 0.5065 | 86.60% | 1,053,966 | 0.8, `to_human` 0.05, OOS 0.04, guard on |
| `architecture/cnn_0.30` | 6 / 9 | inner 0.5646 | 86.95% | 1,051,726 | 0.8, `to_human` 0.05, OOS 0.005, guard on |
| `architecture/cnn_gru_0.30` | 7 / 11 | inner 0.4897 | 87.50% | 1,063,886 | 0.975, `to_fraud` 0.5, OOS 0.002, guard on |
| `architecture/cnn_stack_0.30` | 6 / 10 | inner 0.5136 | 87.00% | 1,051,278 | 0.725, `to_human` 0.02, OOS 0.02, guard on |
| `architecture/expand_contract_0.30` | 13 / 17 | inner 1.3529 | 78.85% | 1,070,878 | 0.825, `to_human` 0.01, OOS 1, guard on |
| `architecture/expand_snap_0.30` | 4 / 8 | inner 0.7393 | 82.70% | 1,058,926 | 0.825, `to_human` 0.05, OOS 0.02, guard on |
| `architecture/flat_0.30` | 5 / 9 | inner 0.7364 | 81.00% | 1,041,742 | 0.95, `to_human` 0.03, OOS 0.002, guard on |
| `architecture/gru_0.15` | 8 / 9 | inner 0.5417 | 87.35% | 1,051,534 | 0.65, `to_human` 0.03, OOS 0.02, guard on |
| `architecture/gru_0.30` | 5 / 9 | inner 0.5154 | 86.60% | 1,051,534 | 0.75, `to_human` 0.075, OOS 0.02, guard on |
| `architecture/gru_0.45` | 8 / 12 | inner 0.5016 | 88.60% | 1,051,534 | 0.675, `to_human` 0.01, OOS 0.005, guard on |
| `architecture/lstm2_0.30` | 8 / 12 | inner 0.5199 | 86.65% | 1,095,438 | 0.85, `to_human` 0.1, OOS 0.005, guard on |
| `architecture/lstm_0.30` | 6 / 10 | inner 0.5044 | 86.35% | 1,062,158 | 0.775, `to_human` 0.05, OOS 0.01, guard on |
| `architecture/ref_0.30` | 7 / 11 | inner 0.4875 | 88.40% | 1,023,118 | 0.6, `to_human` 0.02, OOS 0.005, guard on |
| `architecture/residual_0.30` | 4 / 8 | inner 0.6236 | 84.40% | 1,041,742 | 0.85, `to_human` 0.05, OOS 0.02, guard on |
| `architecture/rnn_0.30` | 10 / 14 | inner 0.5384 | 86.35% | 1,030,286 | 0.65, `to_human` 0.01, OOS 0.002, guard on |
| `architecture/taper_0.30` | 5 / 9 | inner 0.7435 | 81.80% | 1,056,862 | 0.975, `to_fraud` 0.4, OOS 0.04, guard on |
| `architecture/transformer_0.15` | 6 / 10 | inner 0.5571 | 86.85% | 1,065,742 | 0.8, `to_human` 0.02, OOS 0.04, guard on |
| `architecture/transformer_0.30` | 11 / 15 | inner 0.5347 | 88.30% | 1,065,742 | 0.825, `none` 0, OOS 0.005, guard on |
| `architecture/transformer_0.45` | 9 / 11 | inner 0.5155 | 87.15% | 1,065,742 | 0.75, `to_human` 0.05, OOS 0.002, guard on |
| `lstm/attention_lstm_adamw_plateau` | 13 / 19 | inner 0.5438 | 88.35% | — | 0.775, `to_human` 0.05, OOS 0.01, guard on |
| `lstm/bilstm_adam_plateau` | 14 / 20 | inner 0.4945 | 87.70% | — | 0.825, `to_human` 0.03, OOS 0.1, guard on |
| `lstm/bilstm_adamw_fixed` | 7 / 13 | inner 0.5286 | 86.00% | — | 0.725, `to_human` 0.02, OOS 0.1, guard on |
| `lstm/bilstm_adamw_low` | 16 / 22 | inner 0.5165 | 86.20% | — | 0.925, `none` 0, OOS 0.1, guard on |
| `lstm/bilstm_adamw_plateau` | 7 / 13 | inner 0.5286 | 86.00% | — | 0.725, `to_human` 0.02, OOS 0.1, guard on |
| `lstm/bilstm_mlp_adamw_plateau` | 7 / 13 | inner 0.6817 | 83.10% | — | 0.975, `to_fraud` 0.4, OOS 0.002, guard on |
| `lstm/bilstm_rmsprop_plateau` | 19 / 24 | inner 0.5100 | 86.50% | — | 0.95, `to_fraud` 0.5, OOS 0.04, guard on |
| `lstm/cnn2_lstm_adamw_plateau` | 12 / 14 | inner 0.5632 | 87.65% | — | 0.95, `none` 0, OOS 0.005, guard on |
| `lstm/cnn_lstm_adamw_plateau` | 8 / 14 | inner 0.5458 | 86.50% | — | 0.825, `to_human` 0.01, OOS 0.005, guard on |
| `lstm/dense_adamw_plateau` | 8 / 14 | inner 0.4941 | 87.10% | — | 0.675, `to_human` 0.05, OOS 0.01, guard on |
| `lstm/dense_lstm_adamw_plateau` | 15 / 21 | inner 0.5690 | 87.70% | — | 0.85, `to_human` 0.02, OOS 0.02, guard on |
| `lstm/gru_lstm_adamw_plateau` | 7 / 13 | inner 0.5598 | 85.40% | — | 0.775, `to_human` 0.01, OOS 0.02, guard on |
| `lstm/lstm2_adamw_plateau` | 10 / 16 | inner 0.5737 | 87.45% | — | 0.9, `to_human` 0.03, OOS 0.002, guard on |
| `lstm/lstm_adamw_plateau` | 9 / 15 | inner 0.5339 | 86.35% | — | 0.975, `to_fraud` 0.5, OOS 0.005, guard on |
| `lstm/lstm_gru_adamw_plateau` | 6 / 12 | inner 0.5490 | 86.60% | — | 0.825, `to_human` 0.075, OOS 0.005, guard on |
| `lstm/residual_lstm_adamw_plateau` | 9 / 15 | inner 0.5282 | 86.80% | — | 0.975, `to_fraud` 0.3, OOS 0.002, guard on |
| `lstm/rnn_lstm_adamw_plateau` | 8 / 14 | inner 0.5403 | 86.65% | — | 0.725, `to_human` 0.03, OOS 0.005, guard on |
| `stack/bi_cnn_adamw_plateau` | 8 / 14 | inner 0.5175 | 87.80% | — | 0.875, `to_human` 0.075, OOS 0.04, guard on |
| `stack/cnn2_bi_adamw_plateau` | 11 / 17 | inner 0.5413 | 87.55% | — | 0.925, `to_fraud` 0.5, OOS 0.04, guard on |
| `stack/cnn_bi2_adamw_plateau` | 7 / 13 | inner 0.5832 | 86.00% | — | 0.625, `to_human` 0.01, OOS 0.04, guard on |
| `stack/cnn_bi_adamw_plateau` | 9 / 15 | inner 0.5466 | 86.90% | — | 0.825, `to_human` 0.075, OOS 0.005, guard on |
| `stack/cnn_bi_head2_adamw_plateau` | 7 / 13 | inner 0.7021 | 82.65% | — | 0.725, `to_human` 0.01, OOS 0.002, guard on |
| `stack/cnn_bi_skip_adam_plateau` | 15 / 21 | inner 0.5359 | 86.60% | — | 0.775, `to_human` 0.01, OOS 0.01, guard on |
| `stack/cnn_bi_skip_adamw_plateau` | 6 / 12 | inner 0.5143 | 85.65% | — | 0.7, `to_human` 0.05, OOS 0.02, guard on |
| `stack/parallel_adamw_plateau` | 7 / 12 | inner 0.5495 | 87.00% | — | 0.875, `to_human` 0.01, OOS 0.002, guard on |
| `stack/proj_cnn_bi_adamw_plateau` | 10 / 16 | inner 0.5536 | 87.35% | — | 0.575, `to_human` 0.03, OOS 0.002, guard on |
| `encoders/A1_adamw_plateau` | 24 / 24 | inner 0.4988 | 88.35% | 222,777 | 0.625, `to_human` 0.075, OOS 1, guard on |
| `encoders/A2_adamw_plateau` | 24 / 24 | inner 0.4904 | 89.40% | 1,272,717 | 0.875, `to_human` 0.05, OOS 1, guard on |
| `encoders/A3_adamw_plateau` | 15 / 21 | inner 0.4939 | 87.10% | 1,285,965 | 0.975, `none` 0, OOS 1, guard on |
| `encoders/A4_adamw_plateau` | 17 / 19 | inner 0.5071 | 87.10% | 287,653 | 0.775, `to_human` 0.075, OOS 1, guard on |
| `encoders/A5_adamw_plateau` | 10 / 16 | inner 0.5921 | 84.20% | 288,677 | 0.925, `to_human` 0.01, OOS 1, guard on |
| `encoders/H1_adamw_plateau` | 21 / 24 | inner 0.4698 | 89.25% | 1,560,293 | 0.775, `to_human` 0.01, OOS 1, guard on |
| `encoders/H2_adamw_plateau` | 12 / 18 | inner 0.5641 | 85.85% | 1,561,317 | 0.95, `to_human` 0.01, OOS 1, guard on |
| `encoders/H2_oos_adamw_plateau` | 16 / 22 | inner 0.5793 | 85.35% | 1,657,598 | 0.9, `to_human` 0.02, OOS 0.1, guard on |
| `encoders/H3_adamw_plateau` | 16 / 22 | inner 0.4949 | 87.95% | 1,633,893 | 0.8, `to_human` 0.01, OOS 1, guard on |

### Fraud-weighted fit details

| Run | Dropout | Best / stop epoch | Weighted train loss | Inner validation loss |
| --- | ---: | ---: | ---: | ---: |
| `refinement/cnn_stack_arch_w2_42` | 0.30 | 7 / 11 | 0.1731 | 0.5393 |
| `refinement/cnn_stack_w2_42` | 0.30 | 6 / 10 | 0.2064 | 0.5257 |
| `refinement/gru_arch_w2_42` | 0.45 | 7 / 11 | 0.2614 | 0.4890 |
| `refinement/gru_arch_w2_43` | 0.45 | 5 / 9 | 0.4014 | 0.5160 |
| `refinement/gru_arch_w2_44` | 0.45 | 8 / 12 | 0.2053 | 0.4970 |
| `refinement/gru_w2_42` | 0.45 | 6 / 10 | 0.3051 | 0.5020 |
| `refinement/rnn_arch_w2_42` | 0.30 | 10 / 13 | 0.1086 | 0.5381 |
| `refinement/rnn_w2_42` | 0.30 | 10 / 14 | 0.1124 | 0.5492 |
| `refinement/taper_arch_w2_42` | 0.30 | 5 / 9 | 0.8812 | 0.8303 |
| `refinement/taper_w2_42` | 0.30 | 5 / 9 | 0.5262 | 0.7643 |
| `refinement/transformer_arch_w2_42` | 0.45 | 8 / 12 | 0.2773 | 0.5071 |
| `refinement/transformer_w2_42` | 0.45 | 8 / 12 | 0.2726 | 0.5072 |

### Selected policies in the Field A refinement

| Model | Variant | Gate | Selected policy | Minimum familiarity |
| --- | --- | --- | --- | ---: |
| cnn_stack | original | plain | 0.725, `to_human` 0.02, OOS 0.02, guard on | 0 |
| cnn_stack | original | novelty | 0.725, `to_human` 0.02, OOS 0.02, guard on | 0.25 |
| cnn_stack | original | agreement | 0.55, `to_fraud` 0.5, OOS 0.1, guard on | 0 |
| cnn_stack | original | combined | 0.55, `to_fraud` 0.5, OOS 0.1, guard on | 0.25 |
| cnn_stack | w2 | plain | 0.825, `none` 0, OOS 0.01, guard on | 0 |
| cnn_stack | w2 | novelty | 0.825, `none` 0, OOS 0.01, guard on | 0.25 |
| cnn_stack | w2 | agreement | 0.675, `none` 0, OOS 0.1, guard on | 0 |
| cnn_stack | w2 | combined | 0.675, `none` 0, OOS 0.1, guard on | 0.25 |
| cnn_stack | arch_w2 | plain | 0.6, `to_human` 0.02, OOS 0.002, guard on | 0 |
| cnn_stack | arch_w2 | novelty | 0.6, `to_human` 0.02, OOS 0.002, guard on | 0.25 |
| cnn_stack | arch_w2 | agreement | 0.525, `none` 0, OOS 1, guard on | 0 |
| cnn_stack | arch_w2 | combined | 0.525, `none` 0, OOS 1, guard on | 0.25 |
| gru | original | plain | 0.675, `to_human` 0.01, OOS 0.005, guard on | 0 |
| gru | original | novelty | 0.675, `to_human` 0.01, OOS 0.02, guard on | 0.35 |
| gru | original | agreement | 0.6, `to_fraud` 0.5, OOS 0.02, guard on | 0 |
| gru | original | combined | 0.6, `to_fraud` 0.5, OOS 0.02, guard on | 0.25 |
| gru | w2 | plain | 0.625, `to_human` 0.01, OOS 0.02, guard on | 0 |
| gru | w2 | novelty | 0.625, `to_human` 0.01, OOS 0.1, guard on | 0.35 |
| gru | w2 | agreement | 0.625, `none` 0, OOS 0.1, guard on | 0 |
| gru | w2 | combined | 0.625, `none` 0, OOS 0.1, guard on | 0.25 |
| gru | arch_w2 | plain | 0.65, `to_human` 0.1, OOS 0.02, guard on | 0 |
| gru | arch_w2 | novelty | 0.65, `to_human` 0.1, OOS 0.1, guard on | 0.35 |
| gru | arch_w2 | agreement | 0.55, `none` 0, OOS 0.1, guard on | 0 |
| gru | arch_w2 | combined | 0.575, `none` 0, OOS 1, guard on | 0.35 |
| rnn | original | plain | 0.65, `to_human` 0.01, OOS 0.002, guard on | 0 |
| rnn | original | novelty | 0.65, `to_human` 0.01, OOS 0.005, guard on | 0.35 |
| rnn | original | agreement | 0.5, `to_fraud` 0.3, OOS 0.04, guard on | 0 |
| rnn | original | combined | 0.5, `to_fraud` 0.3, OOS 0.04, guard on | 0.25 |
| rnn | w2 | plain | 0.7, `to_human` 0.01, OOS 0.002, guard on | 0 |
| rnn | w2 | novelty | 0.75, `to_human` 0.02, OOS 0.002, guard on | 0.35 |
| rnn | w2 | agreement | 0.525, `none` 0, OOS 0.01, guard on | 0 |
| rnn | w2 | combined | 0.5, `none` 0, OOS 0.01, guard on | 0.25 |
| rnn | arch_w2 | plain | 0.975, `to_fraud` 0.4, OOS 0.01, guard on | 0 |
| rnn | arch_w2 | novelty | 0.975, `to_fraud` 0.4, OOS 0.01, guard on | 0.25 |
| rnn | arch_w2 | agreement | 0.5, `to_fraud` 0.4, OOS 0.01, guard on | 0 |
| rnn | arch_w2 | combined | 0.5, `to_fraud` 0.4, OOS 0.01, guard on | 0.25 |
| taper | original | plain | 0.975, `to_fraud` 0.4, OOS 0.04, guard on | 0 |
| taper | original | novelty | 0.975, `to_fraud` 0.4, OOS 0.04, guard on | 0.45 |
| taper | original | agreement | 0.5, `to_fraud` 0.4, OOS 0.1, guard on | 0 |
| taper | original | combined | 0.5, `to_fraud` 0.4, OOS 0.1, guard on | 0.25 |
| taper | w2 | plain | 0.95, `to_human` 0.02, OOS 0.01, guard on | 0 |
| taper | w2 | novelty | 0.775, `to_human` 0.05, OOS 0.02, guard on | 0.45 |
| taper | w2 | agreement | 0.65, `none` 0, OOS 1, guard on | 0 |
| taper | w2 | combined | 0.525, `none` 0, OOS 1, guard on | 0.35 |
| taper | arch_w2 | plain | 0.8, `none` 0, OOS 0.01, guard on | 0 |
| taper | arch_w2 | novelty | 0.75, `none` 0, OOS 0.02, guard on | 0.35 |
| taper | arch_w2 | agreement | 0.575, `none` 0, OOS 0.02, guard on | 0 |
| taper | arch_w2 | combined | 0.575, `none` 0, OOS 0.1, guard on | 0.25 |
| transformer | original | plain | 0.75, `to_human` 0.05, OOS 0.002, guard on | 0 |
| transformer | original | novelty | 0.75, `to_human` 0.05, OOS 0.002, guard on | 0.25 |
| transformer | original | agreement | 0.7, `none` 0, OOS 1, guard on | 0 |
| transformer | original | combined | 0.7, `none` 0, OOS 1, guard on | 0.25 |
| transformer | w2 | plain | 0.55, `to_human` 0.05, OOS 0.002, guard on | 0 |
| transformer | w2 | novelty | 0.775, `to_human` 0.075, OOS 0.01, guard on | 0.35 |
| transformer | w2 | agreement | 0.525, `none` 0, OOS 0.04, guard on | 0 |
| transformer | w2 | combined | 0.525, `none` 0, OOS 0.04, guard on | 0.25 |
| transformer | arch_w2 | plain | 0.625, `to_human` 0.02, OOS 0.02, guard on | 0 |
| transformer | arch_w2 | novelty | 0.625, `to_human` 0.02, OOS 0.02, guard on | 0.25 |
| transformer | arch_w2 | agreement | 0.5, `to_fraud` 0.4, OOS 0.1, guard on | 0 |
| transformer | arch_w2 | combined | 0.5, `to_fraud` 0.4, OOS 0.1, guard on | 0.25 |
| grid | grid | plain | 0.5, `to_human` 0.1, OOS 1, guard on | 0 |
| grid | grid | novelty | 0.5, `to_human` 0.1, OOS 1, guard on | 0.25 |

## Isolated field follow-up

The sandbox copied the saved neural checkpoint, the grid baseline, and the minimum data and source files. It reproduced every saved neural route on validation and Fields A and B. It also reproduced every saved grid route on validation and Field A. The grid pickle loaded under scikit-learn 1.10.0 and was written under 1.9.1, so this comparison checked the rows as well as the aggregate scores. The client leak check passed, and the combined training data, including OOS, had zero normalized text overlaps with validation or either field sample.

### Error audit

| Split | Median nearest training similarity | Mean unknown-token share per message | Accuracy of raw queue proposals at confidence ≥ 0.65 |
| --- | ---: | ---: | ---: |
| Validation | 0.684 | 2.1% | 96.4% |
| Field A | 0.548 | 4.9% | 85.5% |
| Field B | 0.335 | 72.8% | 50.0% |

Similarity is the maximum cosine similarity to an 8,003-row training index using train-fitted character TF-IDF. All nine Field A fraud misroutes were labelled `freeze_account`. The neural model assigned them FRAUD probabilities between 0.06% and 1.01% and chose another queue with 66.2% to 98.8% confidence. The grid handed off seven of those nine cases. The current neural guard did not fire on the nine residual misses. Field B contains five fraud cases, and the saved model sent three to HUMAN and two to the wrong queue.

### Training and policy selection

- Keep the checkpoint fixed for the policy comparisons. Compare plain thresholds, a separate grid fraud score, agreement with the existing grid route, confident disagreement between top queues, and a minimum similarity screen. Gates defer non-FRAUD proposals. The account guard and OOS handoff apply throughout.
- For the training comparison, keep the 96-unit combined word and character architecture unchanged. Fit an equal-weight control and a 2× FRAUD loss using seed 42. Keep all other classes at weight 1. Use the 6,482/1,621 grouped training split, batch 64, Adam 0.003, weight decay 0.00001, a 30-epoch cap, patience 4, and unweighted stopping loss with improvement 0.001. Refit on all 8,103 rows for the epoch selected by minimum loss. Seeds 43 and 44 replay the same 2× policy.
- Require all client checks, zero validation fraud misroutes, at most four validation OOS auto-routes, and validation cost below the ₹2,045.71 grid. Prefer fewer fraud misroutes on the typo stress check, then proxy coverage and error limits, proxy cost, and validation cost. The stress check transposed two interior letters in one word in 2,010 of the 2,100 project validation messages. It is a proxy for spelling variation. Field messages supplied diagnosis and evaluation scores. Their labels were excluded from weight fitting and threshold selection. The official frozen test remains reserved and no fresh field development labels were available.

| Fit | Best epoch | Stop epoch | Inner cross-entropy |
| --- | ---: | ---: | ---: |
| Equal-weight control, seed 42 | 7 | 11 | 0.4883 |
| 2× FRAUD, seed 42 | 10 | 14 | 0.4894 |
| 2× FRAUD, seed 43 | 7 | 11 | 0.4732 |
| 2× FRAUD, seed 44 | 6 | 10 | 0.4963 |

### Locked field comparison

Each field cell shows fraud misroutes, cost per 1,000, automation, and wrong routes among automated messages.

| Model and policy | Validation cost and fraud / OOS | Field A fraud · cost · automation · wrong | Field B fraud · cost · automation · wrong |
| --- | --- | --- | --- |
| Saved checkpoint, original policy | ₹1,878.10, 0/160 and 4/100 | 9/90 · ₹56,011.11 · 78.6% · 31/283 | 2/5 · ₹112,800.00 · 35.0% · 5/14 |
| Saved checkpoint, grid fraud signal | ₹2,036.19, 0/160 and 3/100 | 6/90 · ₹39,833.33 · 65.3% · 21/235 | 1/5 · ₹61,000.00 · 25.0% · 2/10 |
| Equal-weight refit, grid agreement | ₹1,960.00, 0/160 and 2/100 | 1/90 · ₹11,577.78 · 57.2% · 8/206 | 1/5 · ₹60,400.00 · 30.0% · 2/12 |
| 2× FRAUD refit, grid agreement | ₹2,038.10, 0/160 and 2/100 | 0/90 · ₹6,300.00 · 55.8% · 9/201 | 1/5 · ₹61,700.00 · 27.5% · 3/11 |
| Saved checkpoint, thresholds only | ₹2,019.05, 0/160 and 2/100 | 8/90 · ₹50,900.00 · 67.5% · 23/243 | 2/5 · ₹110,700.00 · 27.5% · 2/11 |
| Saved checkpoint, grid agreement | ₹1,940.95, 0/160 and 3/100 | 1/90 · ₹11,522.22 · 58.6% · 9/211 | 1/5 · ₹60,700.00 · 27.5% · 2/11 |
| Saved checkpoint, novelty gate | ₹2,043.81, 0/160 and 4/100 | 8/90 · ₹50,944.44 · 68.1% · 24/245 | 0/5 · ₹9,300.00 · 22.5% · 0/9 |
| 2× FRAUD seed 43, same policy | ₹2,019.05, 0/160 and 3/100 | 0/90 · ₹6,511.11 · 52.2% · 7/188 | 1/5 · ₹61,000.00 · 25.0% · 2/10 |
| 2× FRAUD seed 44, same policy | ₹2,095.24, 0/160 and 5/100 | 2/90 · ₹18,333.33 · 55.6% · 17/200 | 1/5 · ₹61,400.00 · 30.0% · 3/12 |

### Field trade-offs

- The locked policy for the current weights uses queue threshold 0.80, neural FRAUD review at 0.20, grid FRAUD review at 0.10, and OOS cutoff 0.01. It moved Field A from 9 to 6 fraud misroutes and Field B from 2 to 1. Validation still beat the grid at ₹2,036.19 and met all five terms.
- The equal-weight refit with agreement ranked highest on the pre-field selection. It uses threshold 0.50 and OOS cutoff 0.10. It missed one fraud case in each field sample and its validation cost was ₹1,960.00. It automated 206/360 in A and 12/40 in B.
- The saved checkpoint with agreement reached 1/90 Field A fraud misroutes and correctly routed 58/90 directly to FRAUD, compared with 55/90 for the original policy. On B it sent four of five fraud cases to a person and one to the wrong queue.
- The 2× FRAUD refit with agreement uses threshold 0.70 and OOS cutoff 0.10. At seed 42 it reduced Field A misses to 0/90, with 52 direct FRAUD routes and 38 handoffs. Field A automation was 201/360 (55.8%), with 9/201 (4.5%) misroutes. Seed 43 also reached zero and seed 44 missed two. Each of the three seeds missed one Field B fraud case. Every weighted seed routed zero Field B fraud cases directly.
- The novelty gate (similarity floor 0.35, queue threshold 0.80, fraud review 0.03, OOS cutoff 0.02) handed all five Field B fraud cases to a person and automated 9/40 messages. It missed 8/90 fraud cases on Field A. None of the evaluated candidates passed all applicable client terms on either field sample.
