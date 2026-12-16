/*
 * Logit Virtual Machine
 *
 * Copyright (c) 2023-2026 Cognica, Inc.
 */

/* Native C bridge between logit_vm (Python/ctypes) and libllama (llama.cpp).
 *
 * Exposes:
 *  - Metal/GPU-accelerated model loading & KV-cached autoregressive decoding
 *  - Direct zero-copy access to full-vocabulary raw logits (float32[n_vocab])
 *  - Per-token final-layer AND intermediate-layer hidden states
 *    (native llama_get_embeddings_layer_inp with automatic cb_eval fallback)
 *  - Sequence KV-cache state snapshots for epoch-versioned TypedKVRegister
 *  - Exact GGUF tokenizer & chat template access
 */

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LVM_MAX_CAPTURE_LAYERS 16

typedef struct lvm_layer_capture {
    int32_t target_lid;     /* HF-convention hidden_states index: 0..n_layer */
    char    match_name[32]; /* e.g. "l_out-19" or "inp_embd" or "result_norm" */
    float * dst;            /* caller buffer of size n_tokens * n_embd */
    int32_t n_tokens;
    int32_t n_embd;
    bool    captured;
} lvm_layer_capture;

typedef struct lvm_llama_handle {
    struct llama_model     * model;
    struct llama_context   * ctx;
    const struct llama_vocab * vocab;
    struct llama_batch_ext * batch;

    int32_t n_vocab;
    int32_t n_embd;
    int32_t n_embd_out;
    int32_t n_layer;
    int32_t n_ctx;
    int32_t n_batch;

    /* Fallback cb_eval capture state (zero overhead when capture_active == false) */
    bool              capture_active;
    bool              native_layer_inp_checked;
    bool              native_layer_inp_supported;
    int32_t           n_captures;
    lvm_layer_capture captures[LVM_MAX_CAPTURE_LAYERS];
} lvm_llama_handle;

static bool g_backend_initialized = false;
static bool g_quiet_logs = true;

static void lvm_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (g_quiet_logs) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
        return;
    }
    fputs(text, stderr);
}

static bool lvm_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    lvm_llama_handle * h = (lvm_llama_handle *) user_data;
    if (h == NULL || !h->capture_active || t == NULL) {
        return false;
    }

    const char * name = ggml_get_name(t);
    if (name == NULL || name[0] == '\0') {
        return false;
    }

    int32_t matched_idx = -1;
    for (int32_t i = 0; i < h->n_captures; ++i) {
        if (strcmp(name, h->captures[i].match_name) == 0) {
            matched_idx = i;
            break;
        }
    }
    if (matched_idx < 0) {
        return false;
    }

    if (ask) {
        return true;
    }

    lvm_layer_capture * cap = &h->captures[matched_idx];
    if (t->type == GGML_TYPE_F32 &&
        t->ne[0] == (int64_t) cap->n_embd &&
        t->ne[1] == (int64_t) cap->n_tokens &&
        ggml_is_contiguous(t)) {
        const size_t nbytes = (size_t) cap->n_tokens * (size_t) cap->n_embd * sizeof(float);
        ggml_backend_tensor_get(t, cap->dst, 0, nbytes);
        cap->captured = true;
    }
    return true;
}

void lvm_llama_set_quiet(bool quiet) {
    g_quiet_logs = quiet;
    llama_log_set(lvm_log_callback, NULL);
}

lvm_llama_handle * lvm_llama_open(
    const char * model_path,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t n_gpu_layers,
    int32_t n_threads,
    int32_t n_seq_max
) {
    if (!g_backend_initialized) {
        llama_log_set(lvm_log_callback, NULL);
        llama_backend_init();
        g_backend_initialized = true;
    }

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode    = LLAMA_LOAD_MODE_MMAP;

    struct llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == NULL) {
        return NULL;
    }

    lvm_llama_handle * h = (lvm_llama_handle *) calloc(1, sizeof(lvm_llama_handle));
    if (h == NULL) {
        llama_model_free(model);
        return NULL;
    }

    if (n_ctx <= 0) {
        n_ctx = 4096;
    }
    if (n_batch <= 0) {
        n_batch = 1024;
    }
    if (n_seq_max <= 0) {
        n_seq_max = 2;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) n_ctx;
    cparams.n_batch         = (uint32_t) n_batch;
    cparams.n_ubatch        = (uint32_t) n_batch;
    cparams.n_seq_max       = (uint32_t) n_seq_max;
    cparams.n_outputs_max   = (uint32_t) n_batch;
    cparams.embeddings      = true;
    cparams.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.swa_full        = true;
    cparams.no_perf         = true;
    cparams.cb_eval         = lvm_cb_eval;
    cparams.cb_eval_user_data = h;
    if (n_threads > 0) {
        cparams.n_threads       = n_threads;
        cparams.n_threads_batch = n_threads;
    }

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == NULL) {
        llama_model_free(model);
        free(h);
        return NULL;
    }

    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == NULL) {
        llama_free(ctx);
        llama_model_free(model);
        free(h);
        return NULL;
    }

    h->model      = model;
    h->ctx        = ctx;
    h->vocab      = llama_model_get_vocab(model);
    h->batch      = batch;
    h->n_vocab    = llama_vocab_n_tokens(h->vocab);
    h->n_embd     = llama_model_n_embd(model);
    h->n_embd_out = llama_model_n_embd_out(model);
    h->n_layer    = llama_model_n_layer(model);
    h->n_ctx      = (int32_t) llama_n_ctx(ctx);
    h->n_batch    = (int32_t) llama_n_batch(ctx);
    h->capture_active = false;
    h->native_layer_inp_checked   = false;
    h->native_layer_inp_supported = true;

    return h;
}

void lvm_llama_close(lvm_llama_handle * h) {
    if (h == NULL) {
        return;
    }
    if (h->batch != NULL) {
        llama_batch_ext_free(h->batch);
    }
    if (h->ctx != NULL) {
        llama_free(h->ctx);
    }
    if (h->model != NULL) {
        llama_model_free(h->model);
    }
    free(h);
}

int32_t lvm_llama_n_vocab(const lvm_llama_handle * h)    { return h ? h->n_vocab : 0; }
int32_t lvm_llama_n_embd(const lvm_llama_handle * h)     { return h ? h->n_embd : 0; }
int32_t lvm_llama_n_embd_out(const lvm_llama_handle * h) { return h ? h->n_embd_out : 0; }
int32_t lvm_llama_n_layer(const lvm_llama_handle * h)    { return h ? h->n_layer : 0; }
int32_t lvm_llama_n_ctx(const lvm_llama_handle * h)      { return h ? h->n_ctx : 0; }
int32_t lvm_llama_n_batch(const lvm_llama_handle * h)    { return h ? h->n_batch : 0; }

int32_t lvm_llama_bos(const lvm_llama_handle * h) {
    return h ? (int32_t) llama_vocab_bos(h->vocab) : -1;
}
int32_t lvm_llama_eos(const lvm_llama_handle * h) {
    return h ? (int32_t) llama_vocab_eos(h->vocab) : -1;
}
int32_t lvm_llama_eot(const lvm_llama_handle * h) {
    return h ? (int32_t) llama_vocab_eot(h->vocab) : -1;
}
bool lvm_llama_is_eog(const lvm_llama_handle * h, int32_t token) {
    return h ? llama_vocab_is_eog(h->vocab, (llama_token) token) : false;
}
bool lvm_llama_is_control(const lvm_llama_handle * h, int32_t token) {
    return h ? llama_vocab_is_control(h->vocab, (llama_token) token) : false;
}
const char * lvm_llama_chat_template(const lvm_llama_handle * h) {
    return h ? llama_model_chat_template(h->model, NULL) : NULL;
}
int32_t lvm_llama_model_desc(const lvm_llama_handle * h, char * buf, int32_t buf_size) {
    if (h == NULL || buf == NULL || buf_size <= 0) {
        return -1;
    }
    return llama_model_desc(h->model, buf, (size_t) buf_size);
}

int32_t lvm_llama_tokenize(
    const lvm_llama_handle * h,
    const char * text,
    int32_t text_len,
    int32_t * out_tokens,
    int32_t max_tokens,
    bool add_special,
    bool parse_special
) {
    if (h == NULL || text == NULL) {
        return -1;
    }
    return llama_tokenize(
        h->vocab,
        text,
        text_len,
        (llama_token *) out_tokens,
        max_tokens,
        add_special,
        parse_special
    );
}

int32_t lvm_llama_token_to_piece(
    const lvm_llama_handle * h,
    int32_t token,
    char * buf,
    int32_t buf_len,
    bool special
) {
    if (h == NULL || buf == NULL || buf_len <= 0) {
        return -1;
    }
    return llama_token_to_piece(h->vocab, (llama_token) token, buf, buf_len, 0, special);
}

int32_t lvm_llama_detokenize(
    const lvm_llama_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    char * buf,
    int32_t buf_len,
    bool remove_special,
    bool unparse_special
) {
    if (h == NULL || tokens == NULL || buf == NULL || buf_len <= 0) {
        return -1;
    }
    return llama_detokenize(
        h->vocab,
        (const llama_token *) tokens,
        n_tokens,
        buf,
        buf_len,
        remove_special,
        unparse_special
    );
}

void lvm_llama_memory_clear(lvm_llama_handle * h) {
    if (h != NULL && h->ctx != NULL) {
        llama_memory_clear(llama_get_memory(h->ctx), false);
    }
}

bool lvm_llama_seq_rm(lvm_llama_handle * h, int32_t seq_id, int32_t p0, int32_t p1) {
    if (h == NULL || h->ctx == NULL) {
        return false;
    }
    return llama_memory_seq_rm(llama_get_memory(h->ctx), (llama_seq_id) seq_id, (llama_pos) p0, (llama_pos) p1);
}

void lvm_llama_seq_cp(lvm_llama_handle * h, int32_t src_seq, int32_t dst_seq, int32_t p0, int32_t p1) {
    if (h != NULL && h->ctx != NULL) {
        llama_memory_seq_cp(llama_get_memory(h->ctx), (llama_seq_id) src_seq, (llama_seq_id) dst_seq, (llama_pos) p0, (llama_pos) p1);
    }
}

size_t lvm_llama_state_seq_get_size(lvm_llama_handle * h, int32_t seq_id) {
    if (h == NULL || h->ctx == NULL) {
        return 0;
    }
    return llama_state_seq_get_size(h->ctx, (llama_seq_id) seq_id);
}

size_t lvm_llama_state_seq_get_data(lvm_llama_handle * h, uint8_t * dst, size_t size, int32_t seq_id) {
    if (h == NULL || h->ctx == NULL) {
        return 0;
    }
    return llama_state_seq_get_data(h->ctx, dst, size, (llama_seq_id) seq_id);
}

size_t lvm_llama_state_seq_set_data(lvm_llama_handle * h, const uint8_t * src, size_t size, int32_t dst_seq_id) {
    if (h == NULL || h->ctx == NULL) {
        return 0;
    }
    return llama_state_seq_set_data(h->ctx, src, size, (llama_seq_id) dst_seq_id);
}

int32_t lvm_llama_decode_tokens(
    lvm_llama_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t seq_id,
    bool output_all_tokens,
    bool want_embeddings
) {
    if (h == NULL || tokens == NULL || n_tokens <= 0) {
        return -1;
    }

    h->capture_active = false;
    llama_set_embeddings(h->ctx, want_embeddings);

    /* Process in chunks of n_batch if prompt is longer than n_batch */
    int32_t offset = 0;
    while (offset < n_tokens) {
        int32_t chunk = n_tokens - offset;
        if (chunk > h->n_batch) {
            chunk = h->n_batch;
        }
        bool is_last_chunk = (offset + chunk == n_tokens);

        llama_batch_ext_clear(h->batch);
        for (int32_t i = 0; i < chunk; ++i) {
            int32_t idx = llama_batch_ext_add_token(
                h->batch,
                (llama_seq_id) seq_id,
                (llama_token) tokens[offset + i]
            );
            if (idx < 0) {
                return idx;
            }
            llama_pos pos = (llama_pos) (pos_start + offset + i);
            llama_batch_ext_set_pos(h->batch, idx, &pos);

            bool need_out = false;
            if (output_all_tokens) {
                need_out = true;
            } else if (is_last_chunk) {
                if (i == chunk - 1) {
                    need_out = true;
                } else if (want_embeddings && chunk >= 2 && i == chunk - 2) {
                    need_out = true;
                }
            }
            llama_batch_ext_set_output_logits(h->batch, idx, need_out);
            if (want_embeddings) {
                llama_batch_ext_set_output_embd(h->batch, idx, need_out);
            }
        }

        int32_t rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
        if (rc != 0) {
            return rc;
        }
        offset += chunk;
    }
    return 0;
}

const float * lvm_llama_get_logits_ith(lvm_llama_handle * h, int32_t i) {
    if (h == NULL || h->ctx == NULL) {
        return NULL;
    }
    return llama_get_logits_ith(h->ctx, i);
}

const float * lvm_llama_get_embeddings_ith(lvm_llama_handle * h, int32_t i) {
    if (h == NULL || h->ctx == NULL) {
        return NULL;
    }
    return llama_get_embeddings_ith(h->ctx, i);
}

static void lvm_disable_all_layer_inp(lvm_llama_handle * h) {
    for (int32_t lid = 0; lid < h->n_layer; ++lid) {
        llama_set_embeddings_layer_inp(h->ctx, (uint32_t) lid, false);
    }
}

/* Extract multi-layer prompt token hidden states in a single forward pass.
 *
 * `layer_ids[k]` uses HuggingFace hidden_states indexing:
 *   - 0 <= lid < n_layer : input to transformer block `lid` (== output of block `lid - 1`)
 *   - lid == n_layer or lid < 0 : final RMSNorm output (== llama_get_embeddings_ith)
 *
 * `out_hidden` must have capacity `n_layers_req * n_tokens * n_embd` floats.
 * `out_last_logits` (optional, may be NULL) must have capacity `n_vocab` floats.
 * Returns 0 on success, non-zero error code otherwise.
 */
int32_t lvm_llama_extract_layers(
    lvm_llama_handle * h,
    const int32_t * tokens,
    int32_t n_tokens,
    const int32_t * layer_ids,
    int32_t n_layers_req,
    float * out_hidden,
    float * out_last_logits
) {
    if (h == NULL || tokens == NULL || n_tokens <= 0 || n_tokens > h->n_batch) {
        return -1;
    }
    if (layer_ids == NULL || n_layers_req <= 0 || n_layers_req > LVM_MAX_CAPTURE_LAYERS || out_hidden == NULL) {
        return -2;
    }

    int32_t norm_lids[LVM_MAX_CAPTURE_LAYERS];
    bool need_intermediate = false;
    bool need_final = false;
    for (int32_t k = 0; k < n_layers_req; ++k) {
        int32_t lid = layer_ids[k];
        if (lid < 0) {
            lid = (h->n_layer + 1) + lid;
        }
        if (lid < 0) {
            lid = 0;
        }
        if (lid > h->n_layer) {
            lid = h->n_layer;
        }
        norm_lids[k] = lid;
        if (lid < h->n_layer) {
            need_intermediate = true;
        } else {
            need_final = true;
        }
    }

    const size_t layer_floats = (size_t) n_tokens * (size_t) h->n_embd;
    const size_t layer_bytes  = layer_floats * sizeof(float);

    /* Attempt 1: Native llama_set_embeddings_layer_inp (zero Metal graph break) */
    bool use_native = need_intermediate && h->native_layer_inp_supported;
    if (use_native) {
        lvm_disable_all_layer_inp(h);
        for (int32_t k = 0; k < n_layers_req; ++k) {
            if (norm_lids[k] < h->n_layer) {
                llama_set_embeddings_layer_inp(h->ctx, (uint32_t) norm_lids[k], true);
            }
        }
    }

    bool use_cb = need_intermediate && !use_native;
    h->n_captures = 0;
    if (use_cb) {
        for (int32_t k = 0; k < n_layers_req; ++k) {
            int32_t lid = norm_lids[k];
            if (lid < h->n_layer) {
                lvm_layer_capture * cap = &h->captures[h->n_captures++];
                cap->target_lid = lid;
                if (lid == 0) {
                    snprintf(cap->match_name, sizeof(cap->match_name), "inp_embd");
                } else {
                    snprintf(cap->match_name, sizeof(cap->match_name), "l_out-%d", lid - 1);
                }
                cap->dst      = out_hidden + (size_t) k * layer_floats;
                cap->n_tokens = n_tokens;
                cap->n_embd   = h->n_embd;
                cap->captured = false;
            }
        }
    }

    llama_memory_clear(llama_get_memory(h->ctx), false);
    h->capture_active = use_cb;
    llama_set_embeddings(h->ctx, true);

    llama_batch_ext_clear(h->batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        int32_t idx = llama_batch_ext_add_token(h->batch, 0, (llama_token) tokens[i]);
        if (idx < 0) {
            h->capture_active = false;
            if (use_native) lvm_disable_all_layer_inp(h);
            return idx;
        }
        llama_pos pos = (llama_pos) i;
        llama_batch_ext_set_pos(h->batch, idx, &pos);
        /* Only need all token outputs when requesting final embeddings or native layer_inp */
        bool need_tok_out = (need_final || use_native || (i == n_tokens - 1));
        llama_batch_ext_set_output_logits(h->batch, idx, need_tok_out);
        llama_batch_ext_set_output_embd(h->batch, idx, need_tok_out);
    }

    int32_t rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
    h->capture_active = false;
    if (rc != 0) {
        if (use_native) lvm_disable_all_layer_inp(h);
        return rc;
    }

    /* Check if native layer_inp actually populated tensors */
    bool native_ok = true;
    if (use_native) {
        for (int32_t k = 0; k < n_layers_req; ++k) {
            int32_t lid = norm_lids[k];
            if (lid < h->n_layer) {
                const float * ptr = llama_get_embeddings_layer_inp(h->ctx, (uint32_t) lid);
                if (ptr == NULL) {
                    native_ok = false;
                    break;
                }
                memcpy(out_hidden + (size_t) k * layer_floats, ptr, layer_bytes);
            }
        }
        lvm_disable_all_layer_inp(h);

        if (!native_ok) {
            /* Mark unsupported for this architecture and transparently retry with cb_eval */
            h->native_layer_inp_checked   = true;
            h->native_layer_inp_supported = false;
            return lvm_llama_extract_layers(
                h, tokens, n_tokens, layer_ids, n_layers_req, out_hidden, out_last_logits
            );
        }
        h->native_layer_inp_checked = true;
    }

    if (use_cb) {
        for (int32_t c = 0; c < h->n_captures; ++c) {
            if (!h->captures[c].captured) {
                return -100 - c;
            }
        }
    }

    if (need_final) {
        for (int32_t k = 0; k < n_layers_req; ++k) {
            if (norm_lids[k] == h->n_layer) {
                float * dst = out_hidden + (size_t) k * layer_floats;
                for (int32_t i = 0; i < n_tokens; ++i) {
                    const float * row = llama_get_embeddings_ith(h->ctx, i);
                    if (row == NULL) {
                        return -200 - i;
                    }
                    memcpy(dst + (size_t) i * (size_t) h->n_embd, row, (size_t) h->n_embd * sizeof(float));
                }
            }
        }
    }

    if (out_last_logits != NULL) {
        const float * last_l = llama_get_logits_ith(h->ctx, -1);
        if (last_l == NULL) {
            return -300;
        }
        memcpy(out_last_logits, last_l, (size_t) h->n_vocab * sizeof(float));
    }

    return 0;
}
