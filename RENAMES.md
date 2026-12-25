# Variable names: old to new

Only names changed. The compiled program is identical.

## Structure fields

| Structure | Old | New |
|---|---|---|
| Tokenizer | `nm` | `num_merges` |
| Tokenizer | `ma` | `merge_left` |
| Tokenizer | `mb` | `merge_right` |
| Tokenizer | `str` | `token_bytes` |
| Tokenizer | `slen` | `token_length` |
| Tokenizer | `hk` | `pair_keys` |
| Tokenizer | `hv` | `pair_ranks` |
| Tokenizer | `hcap` | `pair_table_size` |
| Config | `V` | `vocab_size` |
| Config | `T` | `seq_len` |
| Config | `C` | `embed_dim` |
| Config | `NH` | `num_heads` |
| Config | `L` | `num_layers` |
| Config | `win` | `window` |
| Config | `sink` | `sink_count` |
| Sparse | `win` | `window` |
| Sparse | `sink` | `sink_count` |
| Sparse | `km` | `max_keys` |
| Ptrs | `wte` | `token_embedding` |
| Ptrs | `lnfw` | `final_norm_gain` |
| Ptrs | `lnfb` | `final_norm_bias` |
| Ptrs | `l` | `layers` |
| LayerPtrs | `ln1w` | `attn_norm_gain` |
| LayerPtrs | `ln1b` | `attn_norm_bias` |
| LayerPtrs | `qkvw` | `qkv_weight` |
| LayerPtrs | `qkvb` | `qkv_bias` |
| LayerPtrs | `apw` | `attn_proj_weight` |
| LayerPtrs | `apb` | `attn_proj_bias` |
| LayerPtrs | `ln2w` | `mlp_norm_gain` |
| LayerPtrs | `ln2b` | `mlp_norm_bias` |
| LayerPtrs | `fcw` | `mlp_up_weight` |
| LayerPtrs | `fcb` | `mlp_up_bias` |
| LayerPtrs | `fpw` | `mlp_down_weight` |
| LayerPtrs | `fpb` | `mlp_down_bias` |
| Model | `c` | `config` |
| Model | `n` | `param_count` |
| Model | `m` | `adam_mean` |
| Model | `v` | `adam_variance` |
| Model | `P` | `weights` |
| Model | `G` | `weight_grads` |
| Model | `mixed` | `mixed_activations` |
| Model | `optim` | `optimizer` |
| Model | `act` | `activation_ids` |
| Model | `abl_l` | `ablate_layer` |
| Model | `abl_j` | `ablate_unit` |
| Model | `rcos` | `rope_cos` |
| Model | `rsin` | `rope_sin` |
| Model | `tok` | `tokenizer` |
| LayerActs | `ln1` | `attn_norm_out` |
| LayerActs | `ln1m` | `attn_norm_mean` |
| LayerActs | `ln1r` | `attn_norm_inv_std` |
| LayerActs | `atty` | `attn_mix` |
| LayerActs | `att` | `attn_probs` |
| LayerActs | `ap` | `attn_proj_out` |
| LayerActs | `res2` | `after_attn` |
| LayerActs | `ln2` | `mlp_norm_out` |
| LayerActs | `ln2m` | `mlp_norm_mean` |
| LayerActs | `ln2r` | `mlp_norm_inv_std` |
| LayerActs | `fch` | `mlp_hidden` |
| LayerActs | `fchg` | `mlp_activated` |
| LayerActs | `fp` | `mlp_out` |
| LayerActs | `res3` | `block_out` |
| Acts | `B` | `batch_size` |
| Acts | `T` | `seq_len` |
| Acts | `n_act` | `active_layers` |
| Acts | `first_train` | `first_trained_layer` |
| Acts | `km` | `max_keys` |
| Acts | `enc` | `embedded` |
| Acts | `last` | `last_block_out` |
| Acts | `lnf` | `final_norm_out` |
| Acts | `lnfm` | `final_norm_mean` |
| Acts | `lnfr` | `final_norm_inv_std` |
| Acts | `dres` | `grad_residual` |
| Acts | `dlnf` | `grad_final_norm` |
| Acts | `dfchg` | `grad_mlp_activated` |
| Acts | `dfch` | `grad_mlp_hidden` |
| Acts | `dln2` | `grad_mlp_norm` |
| Acts | `datty` | `grad_attn_mix` |
| Acts | `dqkv` | `grad_qkv` |
| Acts | `dln1` | `grad_attn_norm` |
| Acts | `la` | `layer` |
| Acts | `own` | `trained_layer` |
| Acts | `nb` | `num_blocks` |
| Acts | `tq` | `teacher_probs` |
| Acts | `lam` | `distill_weight` |
| Acts | `lam_row0` | `distill_first_row` |
| Range | `off` | `offset` |
| Range | `len` | `length` |
| Range | `lrmul` | `lr_multiplier` |
| KVCache | `T` | `capacity` |
| KVCache | `n` | `count` |
| KVCache | `k` | `keys` |
| KVCache | `v` | `values` |
| KVCache | `tok` | `tokens` |
| KVCache | `idx` | `key_indices` |
| KVCache | `x` | `residual` |
| KVCache | `h` | `norm_out` |
| KVCache | `y` | `attn_out` |
| KVCache | `hid` | `mlp_hidden` |
| KVCache | `hidg` | `mlp_activated` |
| KVCache | `sc` | `attn_scores` |
| LMat | `out` | `out_dim` |
| LMat | `in` | `in_dim` |
| LMat | `W` | `weight` |
| LMat | `dW` | `weight_grad` |
| LMat | `W0` | `base_weight` |
| LMat | `A` | `down` |
| LMat | `B` | `up` |
| LMat | `gA` | `grad_down` |
| LMat | `gB` | `grad_up` |
| LMat | `mA` | `down_mean` |
| LMat | `vA` | `down_variance` |
| LMat | `mB` | `up_mean` |
| LMat | `vB` | `up_variance` |
| Lora | `r` | `rank` |
| Lora | `L` | `num_layers` |
| Lora | `C` | `embed_dim` |
| Lora | `nm` | `num_matrices` |
| Lora | `m` | `matrices` |
| Sink | `n` | `length` |
| Sink | `cap` | `capacity` |
| Word | `off` | `offset` |
| Word | `len` | `length` |
| Word | `cnt` | `count` |
| Word | `sym` | `symbols` |
| Teacher | `m` | `model` |
| Teacher | `a` | `acts` |
| Teacher | `B` | `batch_size` |
| Teacher | `T` | `seq_len` |
| Teacher | `depth` | `num_layers` |
| Tui | `M` | `model` |
| Tui | `B` | `batch_size` |
| Tui | `accum` | `accumulate` |
| Tui | `len` | `reply_length` |
| Tui | `temp` | `temperature` |
| Tui | `hist` | `history` |
| Tui | `cur_id` | `current_id` |
| Tui | `cur_name` | `current_name` |

## Globals and constants

| Old | New |
|---|---|
| `raw` | `text_bytes` |
| `nraw` | `text_length` |
| `data` | `token_ids` |
| `ndata` | `token_count` |
| `nval` | `val_token_count` |
| `dmask` | `answer_mask` |
| `ntier` | `tier_count` |
| `tier_tok` | `tier_start` |
| `topt` | `train_options` |
| `MAXL` | `MAX_LAYERS` |
| `MAXT` | `MAX_SEQ_LEN` |
| `MAXV` | `MAX_VOCAB` |
| `NACT` | `NUM_ACTIVATIONS` |
| `MAXR` | `MAX_RANGES` |
| `MAXTIER` | `MAX_TIERS` |
| `MAXCHUNK` | `MAX_CHUNK` |
| `NHDR` | `HEADER_INTS` |
| `NM` | `MATRICES_PER_LAYER` |

## Variables inside functions

### rng.c

- `fnv1a`: p → bytes, n → length, h → hash

### model.c

- `layout`: M → model, p → ptrs, c → config, n → offset, C → embed_dim, l → layer
- `layer_size`: c → config, C → embed_dim
- `fill_normal`: p → values, n → count, sd → std_dev
- `fill_const`: p → values, n → count, x → value
- `model_init`: M → model, c → config, sd → std_dev, C → embed_dim, l → layer, hs → head_size, h2 → half_head, t → position, i → pair, ang → angle
- `set_act_mode`: M → model, j → unit

### sparse_attention.c

- `sparse_km`: T → seq_len, win → window, sink → sink_count, k → max_keys
- `sparse_keys`: t → position, win → window, sink → sink_count, idx → key_indices, n → num_keys, j → key_pos, lo → window_start, k → step, kmin → first_step, kmax → last_step

### activations.c

- `act_f`: a → activation, th → tanh_term, t → tanh_x, sg → sigmoid_x
- `act_d`: a → activation, th → tanh_term, t → tanh_x, sg → sigmoid_x

### kernels_forward.c

- `encoder_forward`: tok → tokens, wte → token_embedding, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, b → batch, t → position, o → dest, e → embedding_row
- `rope_head`: x → vec, hs → head_size, cs → cos_table, sn → sin_table, sgn → direction, h2 → half_head, a → first, b → second, c → cos_val, s → sin_val
- `rope_rows`: B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, cs → cos_table, sn → sin_table, sgn → direction, hs → head_size, h2 → half_head, b → batch, t → position, h → head
- `layernorm_forward`: inp → input, w → gain, b → bias, N → num_rows, C → embed_dim, n → row, x → in_row, m → mean_val, v → sq_sum, s → inv_std, o → out_row, rstd → inv_std_out, mean → mean_out
- `matmul_forward`: inp → input, W → weight, N → num_rows, Ci → in_dim, Co → out_dim, n → row, o → out_row, j → out_col, x → in_row, w → weight_row, s → sum
- `attention_forward`: att → attn_probs, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, sp → sparse, hs → head_size, b → batch, t → position, h → head, idx → key_indices, n → num_keys, q → query, a → probs, mx → max_score, ci → key_num, k → key, s → score, sum → total, o → out_vec, v → value
- `act_forward`: inp → input, H → hidden_dim, act → activation_ids, r → row, x → in_row, o → out_row, j → unit
- `residual_forward`: a → first, b → second, N → count

### kernels_backward.c

- `encoder_backward`: dwte → grad_embedding, dout → grad_out, tok → tokens, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, b → batch, t → position, d → grad_row, e → embedding_grad_row
- `layernorm_backward`: dinp → grad_input, dw → grad_gain, db → grad_bias, dout → grad_out, inp → input, w → gain, rstd → inv_std, N → num_rows, C → embed_dim, n → row, d → grad_row, x → in_row, di → grad_in_row, m → mean_val, s → inv_std_val, a → grad_sum, b → grad_dot, nm → normalized, dn → grad_normalized
- `matmul_backward`: dinp → grad_input, dW → grad_weight, dB → grad_bias, dout → grad_out, inp → input, W → weight, N → num_rows, Ci → in_dim, Co → out_dim, j → out_col, sum → total, n → row, di → grad_in_row, g → grad, w → weight_row, dw → grad_weight_row, db → bias_sum, x → in_row
- `attention_backward`: dqkv → grad_qkv, dout → grad_out, att → attn_probs, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, sp → sparse, hs → head_size, b → batch, h → head, datt → grad_probs, idx → key_indices, t → position, n → num_keys, a → probs, d → grad_row, q → query, dq → grad_query, dot → weighted_sum, ci → key_num, v → value, dv → grad_value, s → sum, k → key, dk → grad_key, g → grad_score
- `act_backward`: dinp → grad_input, inp → input, dout → grad_out, H → hidden_dim, act → activation_ids, r → row, o → offset, j → unit

### acts_memory.c

- `aalloc`: a → acts, n → count, p → memory
- `layer_alloc`: a → acts, L → layer, c → config, BT → num_positions, C → embed_dim, NH → num_heads, T → seq_len
- `acts_alloc`: a → acts, c → config, B → batch_size, T → seq_len, n_act → active_layers, first_train → first_trained_layer, BT → num_positions, C → embed_dim, V → vocab_size, l → layer
- `acts_free`: a → acts

### forward_backward.c

- `sparse_of`: c → config, a → acts
- `forward`: M → model, a → acts, tok → tokens, tgt → targets, c → config, P → weights, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, inp → layer_input, l → layer, L → layer_acts, n → position, nv → num_targets, x → logits_row, pr → probs_row, mx → max_logit, sum → total
- `backward`: M → model, a → acts, tok → tokens, tgt → targets, train_emb → train_embedding, gscale → grad_scale, c → config, P → weights, G → grads, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, ft → first_trained, nv → num_targets, n → position, pr → probs_row, q → teacher_row, l → layer, inp → layer_input, L → layer_acts

### optimizer.c

- `rg`: p → start, len → length, lm → lr_multiplier
- `trainable_ranges`: M → model, ft → first_trained, r → ranges, n → num_ranges, c → config, C → embed_dim, l → layer, lm → lr_multiplier, n_act → active_layers, train_emb → train_embedding
- `mm`: Cm → product, A → left, B → right, m → rows, k → inner, n → cols, i → row, ci → out_row, j → col, p → t, a → left_val, bp → right_row
- `mmt`: A → product, X → matrix, m → rows, n → cols, i → row, j → col, s → sum, xi → row_i, xj → row_j, p → t
- `muon_orthogonalize`: X → grad, tr → transposed, m → short_side, n → long_side, Y → scaled, A → gram, B → poly, Tm → next, sq → sum_squares, i → row, j → col, v → value, inv → inv_norm, a → coef_a, b → coef_b, c → coef_c, it → iteration
- `muon_matrix`: M → model, r → range, lrk → lr, wd → weight_decay, coef → clip_scale, mu → momentum, n → count, u → update, g → grad
- `adamw_step`: M → model, r → ranges, nr → num_ranges, t → step, wd → weight_decay, clip → max_norm, sq → sum_squares, k → range_num, g → grad, b1 → beta1, b2 → beta2, eps → epsilon, c1 → correction1, c2 → correction2, lrk → range_lr, j → param

### stacking.c

- `grow_copy`: M → model, old → old_layers, new_ → new_layers, ls → layer_params, i → layer

### model_io.c

- `model_hdr_bytes`: M → model
- `model_free`: M → model
- `model_to_buf`: M → model, len → length, pb → param_bytes, hb → header_bytes, b → buffer, h → header, m → merge, ab → pair
- `buf_hdr_bytes`: b → buffer, len → length, nm → num_merges, hb → header_bytes
- `model_from_buf`: M → model, b → buffer, len → length, err → error, en → error_size, hb → header_bytes, h → header, c → config, nm → num_merges, n → param_count, m → merge, ab → pair, tk → tokenizer, tmp → ptrs

### save_load.c

- `write_file_atomic`: b → buffer, len → length, d → device, tn → tmp_size, tmp → tmp_path, f → file, st → file_info
- `save_model`: M → model, len → length, b → buffer
- `load_model`: M → model, f → file, n → file_size, b → buffer, err → error
- `model_resize`: M → model, newL → new_layers, N → resized, c → config, C → embed_dim, ls → layer_params, l → layer

### tokenizer.c

- `tok_free`: t → tokenizer, i → id
- `pair_key`: a → left, b → right
- `pair_hash`: k → key
- `tok_finalize`: t → tokenizer, n → num_tokens, m → merge, a → left, b → right, la → left_length, lb → right_length, s → slot
- `tok_rank`: t → tokenizer, a → left, b → right, s → slot
- `cclass`: c → byte
- `chunk_end`: s → text, n → length, i → start, j → end, cl → byte_class
- `tok_show`: t → tokenizer, cap → capacity, o → written, c → byte
- `tok_train`: tk → tokenizer, txt → text, n → length, cap → table_size, nw → num_words, wcap → word_capacity, tab → table, w → words, s2 → probe, i → start, e → end, len → chunk_length, s → slot, k → word, tot → total_symbols, j → pos, pk → count_keys, pc → pair_counts, pcap → count_capacity, ma → merge_left, mb → merge_right, nm → num_merges, m → merge, bk → best_key, bc → best_count, a → left, b → right, id → new_id, sy → symbols, L → num_symbols, o → kept
- `tok_encode`: t → tokenizer, s → text, n → length, no → num_out, buf → symbols, i → start, e → end, len → chunk_length, k → pos, bi → best_pos, r → rank, best → best_rank

### lora.c

- `mat_list`: M → model, Lr → lora, C → embed_dim, k → matrix_num, l → layer, w → weights, g → grads, o → out_dims, in → in_dims, j → which
- `mat_apply`: m → mat, r → rank, s → scale, nw → num_weights, o → out_row, w → weight_row, w0 → base_row, b → up_row, k → t, sb → scaled_up, a → down_row
- `base_hash`: Lr → lora, h → hash, k → matrix_num, p → bytes, n → num_bytes
- `lora_enable`: M → model, r → rank, Lr → lora, k → matrix_num, m → mat, nw → num_weights, na → down_size, nb → up_size
- `lora_params`: M → model, n → total, Lr → lora, k → matrix_num
- `lora_rank`: M → model
- `lora_merge`: M → model
- `lora_free`: M → model
- `lora_reset_opt`: M → model, Lr → lora, k → matrix_num, m → mat, na → down_size, nb → up_size
- `mat_grads`: m → mat, r → rank, s → scale, o → out_row, dw → grad_row, k → t, a → down_row, acc → total, ga → grad_down_row, sb → scaled_up
- `lora_grads`: M → model, Lr → lora, s → scale, k → matrix_num
- `lora_apply`: M → model, Lr → lora, s → scale, k → matrix_num
- `lora_disable`: M → model, Lr → lora, s → scale, k → matrix_num
- `lora_step`: M → model, t → step, clip → max_norm, Lr → lora, r → rank, s → scale, sq → sum_squares, k → matrix_num, m → mat, na → down_size, nb → up_size, b1 → beta1, b2 → beta2, eps → epsilon, c1 → correction1, c2 → correction2, g → grad, coef → clip_scale
- `lora_release`: Lr → lora, k → matrix_num, m → mat
- `lora_save`: M → model, Lr → lora, f → file, h → header, k → matrix_num, m → mat, bad → failed
- `lora_load`: M → model, err → error, errn → error_size, f → file, h → header, Lr → lora, k → matrix_num, m → mat
- `lora_selftest`: c → config, M → model, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, x → inputs, y → targets, Lr → lora, k → check, a → acts, eps → epsilon, bad → failures, m → mat, isA → is_down, n → size, j → entry, p → weight, ana → analytic, lp → loss_plus, lm → loss_minus, num → numeric, rel → rel_error

### distill.c

- `teacher_new`: M → model, B → batch_size, T → seq_len, depth → num_layers, len → length, buf → buffer, err → error
- `teacher_apply`: t → teacher, x → inputs, y → targets, lam → weight, row0 → first_row
- `teacher_kl`: y → targets, V → vocab_size, row0 → first_row, kl → total_kl, n → count, T → seq_len, r → row, q → teacher_row, p → student_row
- `distill_selftest`: c → config, M → model, B → batch_size, T → seq_len, C → embed_dim, V → vocab_size, NH → num_heads, BT → num_positions, x → inputs, y → targets, lam → weight, a → acts, ce → cross_entropy, cel → plain_loss, eps → epsilon, bad → failures, k → check, j → param, ana → analytic, lp → loss_plus, lm → loss_minus, num → numeric, rel → rel_error, kl0 → kl_at_start

### data.c

- `raw_set`: b → buffer, n → length
- `data_load_tiers`: n → num_files, all → joined, len → length, k → file_num, f → file, sz → size
- `data_set_progress`: p → fraction
- `data_tiers_open`: k → tier
- `make_synthetic`: n → wanted, S → subjects, Vb → verbs, O → endings, buf → buffer, len → length
- `try_load_file`: n → length, b → buffer, f → file
- `build_answer_mask`: bm → byte_mask, s → reply_start, e → reply_end, on → num_on, k → token_num
- `tokenize_data`: k → tier, t → num_tokens, j → tier
- `data_split`: T → seq_len, v → wanted, w → minimum
- `get_val_batch`: x → inputs, y → targets, B → batch_size, T → seq_len, j → batch_num, W → num_windows, b → row, o → start, t → position
- `ensure_tokenizer`: M → model
- `get_batch`: x → inputs, y → targets, B → batch_size, T → seq_len, lo → tier_begin, span → tier_span, w → tier_weight, nt → num_open, wsum → weight_total, k → tier, a → begin, e → end, b → row, o → start, r → pick, t → position

### kv_generate.c

- `ln_row`: x → input, w → gain, b → bias, C → embed_dim, m → mean_val, v → sq_sum, s → inv_std
- `matvec`: o → out, x → input, W → weight, Ci → in_dim, Co → out_dim, j → out_col, w → weight_row, s → sum
- `kv_init`: M → model, kc → cache, c → config, C → embed_dim
- `kv_step`: M → model, kc → cache, c → config, P → weights, C → embed_dim, NH → num_heads, hs → head_size, h2 → half_head, V → vocab_size, T → seq_len, pos → position, l → layer, h → head, kl → layer_keys, vl → layer_values, n → num_keys, q → query, mx → max_score, sum → total, ci → key_num, k → key, s → score, o → out_vec, v → value
- `kv_push`: M → model, kc → cache, tmp → recent
- `u8_put`: u → utf8, c → byte
- `sink_put`: s → sink, p → bytes, n → length
- `generate_ex`: M → model, n_tokens → max_tokens, temp → temperature, T → seq_len, V → vocab_size, nvalid → num_valid, pt → prompt_tokens, np → prompt_count, pr → probs, k → step, x → logits, mx → max_logit, sum → total, u → target, acc → running, sl → piece_length, cut → cut_at, hold → held, s → stop_num, ls → stop_length, kk → overlap, kc → cache, npend → pending_length, pend → pending, plen → prompt_length
- `generate`: M → model, n_tokens → max_tokens, temp → temperature
- `talk_turn`: M → model, hist → history, n_tokens → max_tokens, temp → temperature, fh → fact_header, prevq → previous_question, p → last_user, q → found, l → length, n → history_length, rl → reply_length, need → needed
- `talk_loop`: M → model, temp → temperature, len → max_tokens
- `chat_loop`: M → model, temp → temperature, len → max_tokens

### train.c

- `params_hash`: M → model
- `opt_name`: n → size, s → name
- `opt_save`: M → model, pb → param_bytes, len → length, b → buffer, h → header
- `opt_restore`: M → model, f → file, h → header
- `top1_acc`: a → acts, y → targets, n → count, V → vocab_size, ok → correct, cnt → scored, p → probs_row, v → token
- `hms`: s → seconds, n → size, t → whole
- `checkpoint`: M → model, len → length, b → buffer
- `val_loss`: M → model, a → acts, x → inputs, y → targets, B → batch_size, T → seq_len, bpb → bits_per_byte, s → loss_sum, j → batch_num, l → loss, cnt → scored
- `train_steps`: M → model, ft → first_trained, B → batch_size, c → config, T → seq_len, x → inputs, y → targets, r → ranges, nr → num_ranges, a → acts, k → range_num, tch → teacher, klv → kl_value, t0 → start_time, secs → seconds, e1 → elapsed_text, e2 → left_text, sf → start_frac, el → elapsed, pos → schedule_pos, cs → schedule_scale, acc → accuracy, sc → schedule_text, gn → gnorm_text, lv → loss_value, cf → conf_text, l → length, vl → val, bpb → bits_per_byte, ntrain → num_trainable
- `teach_row`: M → model, x → inputs, y → targets, T → seq_len, n → length, m → num_tokens, p → found, ans → answer_start, k → i, t → position, in_ans → in_answer
- `teach_loss`: M → model, ac → acts, x → inputs, y → targets, B → batch_size, T → seq_len
- `teach_pair`: M → model, q → question, a → answer, c → config, T → seq_len, B → batch_size, x → inputs, y → targets, r → ranges, nr → num_ranges, ac → acts, l0 → first_loss, l1 → last_loss, s → step, b → row, k → slot, ntok → num_tokens

### analyze.c

- `analyze`: M → model, Be → num_batches, T → seq_len, H → hidden_dim, L → num_layers, x → inputs, y → targets, a → acts, sum → totals, cnt → unit_counts, j → unit, l → layer, k → activation, tot → column_totals, v → row_values

### main.c

- `parse_list`: s → text, out → values, n → count, len → length, buf → copy, t → item
- `facts_cli`: eq → equals_sign, fh → fact_header, n → length
- `setup_lora`: M → model, r → rank, err → error
- `run_stages`: M → model, ns → num_stages, B → batch_size, s → stage, ft → first_trained
- `main`: nif → num_ingest_files, B → batch_size, T → seq_len, C → embed_dim, NH → num_heads, win → window, genlen → generate_length, accum → accumulate, np → num_paths, tok → path, M → model, ns → num_stages, c → config, tk → tokenizer

### tui.c

- `confirm`: q → question
- `split_train_arg`: a → trimmed, sp → last_space, num → number, h → hours_value
- `tui_train`: T → seq_len
- `tui_teach`: q → question, a → answer, as → answer_line, p → search, l0 → first_loss, l1 → last_loss, n → num_steps, nh → new_history
- `cmd_load`: err → error, n → length, f → file, b → buffer, sz → file_size, N → loaded
- `cmd_delete_model`: nm → name
- `cmd_new`: embd → embed_dim, seq → seq_len, heads → num_heads, win → window, bad → failed, eq → equals_sign, v → value, c → config, tok → word
- `cmd_grow`: add → extra_layers, old → old_layers, n → new_layers
- `cmd_fact`: a → text, sp → space, sub → subcommand, vs → value_start, kw → keywords, fh → fact_header, was → was_enabled
- `cmd_lora`: M → model, a → text, err → error, p → path, r → rank, sp → space, al → alpha
- `cmd_ingest`: nf → num_files, tok → word
- `cmd_curriculum`: np → num_paths, tok → word
- `tui`: B → batch_size, accum → accumulate, len → reply_length

### selftest.c

- `loss_at`: M → model, a → acts, x → inputs, y → targets
- `sk_allowed`: t → position, j → key_pos, win → window, sink → sink_count
- `selftest_sparse`: cfg → settings, bad → failures, q → setting, T → seq_len, km → max_keys, t → position, n → num_keys, cnt → expected_count, idx → key_indices, j → key_pos
- `selftest_tokenizer`: txt → text, n → length, wd → words, bad → failures, nt → num_tokens, o → decoded_length, dec → decoded, rb → random_bytes, nr → num_random_tokens, c → config, M → model, R → reloaded, err → error, len → buffer_length, buf → buffer, rc → status, tk → tokenizer, n2 → num_reloaded_tokens
- `selftest_one`: c → config, M → model, B → batch_size, T → seq_len, x → inputs, y → targets, a → acts, eps → epsilon, bad → failures, k → check, j → param, lp → loss_plus, lm → loss_minus, num → numeric, ana → analytic, rel → rel_error, f → frozen_acts, r → ranges, nr → num_ranges
- `selftest_extras`: bad → failures, c → config, M → model, r → ranges, nr → num_ranges, txt → text, n → length, k → check, mb → mask_bad, on → should_count, off → should_skip, ob → ortho_bad, R → rows, Cc → cols, X → matrix, v → probe, vv → probe_norm, ww → result_norm, s → sum
- `selftest`: xs → test_points, bad → failures, k → activation, e → epsilon, num → numeric, ana → analytic, rel → rel_error, r → failed

### facts.c

- `normalize`: in → input, n → capacity, k → written, p → cursor
- `kw_match`: kw → keywords, buf → copy, w → word, nw → clean_word, pat → pattern
- `fexec`: e → error, r → status
- `facts_set`: kw → keywords, def → default_keywords, p → cursor, r → failed, st → statement
- `facts_select`: q1 → question, q2 → previous_question, outn → capacity, a → clean_question, b → clean_previous, n → length

### database.c

- `db_ingest`: nf → num_files, f → file, fsz → file_size, buf → buffer, n → length, pos → position, raw_tot → raw_total, comp_tot → compressed_total, len → chunk_length, cap → capacity, z → compressed, zn → compressed_size
- `db_next`: bn → blob_size, len → length
- `db_load_text`: nd → num_chunks, tmp → joined, buf → chunk, len → length
- `mdb_save`: sh → shuffled, hb → header_bytes, len → length, cap → capacity, z → compressed, zn → compressed_size, rc → status, M → model, nn → name_size
- `mdb_load`: sh → shuffled, buf → buffer, bn → blob_size, got → unpacked_size, rc → status, hb → header_bytes, nn → name_size, en → error_size
- `mdb_name`: nn → name_size

## Later rename (per-node activations)

- `Model.mixed` / `mixed_activations` → `activation_mode` (0 GELU, 1 mixed, 2 per node)
