#ifndef _RKLLM_H_
#define _RKLLM_H_
#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

#define CPU0 (1 << 0)  // 0x01
#define CPU1 (1 << 1)  // 0x02
#define CPU2 (1 << 2)  // 0x04
#define CPU3 (1 << 3)  // 0x08
#define CPU4 (1 << 4)  // 0x10
#define CPU5 (1 << 5)  // 0x20
#define CPU6 (1 << 6)  // 0x40
#define CPU7 (1 << 7)  // 0x80

/**
 * @typedef LLMHandle
 * @brief A handle used to manage and interact with the large language model.
 */
typedef void* LLMHandle;

/**
 * @enum LLMCallState
 * @brief Describes the possible states of an LLM call.
 */
typedef enum {
    RKLLM_RUN_NORMAL  = 0, /**< The LLM call is in a normal running state. */
    RKLLM_RUN_WAITING = 1, /**< The LLM call is waiting for complete UTF-8 encoded character. */
    RKLLM_RUN_FINISH  = 2, /**< The LLM call has finished execution. */
    RKLLM_RUN_ERROR   = 3, /**< An error occurred during the LLM call. */
} LLMCallState;

/**
 * @enum RKLLMInputType
 * @brief Defines the types of inputs that can be fed into the LLM.
 */
typedef enum {
    RKLLM_INPUT_PROMPT      = 0, /**< Input is a text prompt. */
    RKLLM_INPUT_TOKEN       = 1, /**< Input is a sequence of tokens. */
    RKLLM_INPUT_EMBED       = 2, /**< Input is an embedding vector. */
    RKLLM_INPUT_MULTIMODAL  = 3, /**< Input is multimodal (e.g., text and image). */
} RKLLMInputType;

/**
 * @enum RKLLMInferMode
 * @brief Specifies the inference modes of the LLM.
 */
typedef enum {
    RKLLM_INFER_GENERATE                    = 0, /**< The LLM generates text based on input. */
    RKLLM_INFER_GET_LAST_HIDDEN_LAYER       = 1, /**< The LLM retrieves the last hidden layer for further processing. */
    RKLLM_INFER_GET_LOGITS                  = 2, /**< The LLM retrieves logits for further processing. */
} RKLLMInferMode;

/**
 * @brief Function pointer type for callback to get LLM embeddings
 * @param userdata Pointer to user-defined data
 * @param tokens Array of token IDs
 * @param num_tokens Number of tokens in the tokens array
 * @param embed Pointer to buffer that will store the embedding output
 * @param len Length of the embedding buffer in bytes
 * @return Returns 0 on success, non-zero value on failure
 */
typedef int (*LLMGetEmbedCallback)(void* userdata, int32_t* tokens, uint64_t num_tokens, void* embed, uint64_t len);

/**
 * @typedef LLMTokenizerCallback
 * @brief Callback function to handle tokenization.
 * @param userdata Pointer to user data for the callback.
 * @param text Pointer to the input text.
 * @param text_len Length of input text in bytes.
 * @param tokens Pointer to the array of token IDs.
 * @param n_tokens_max Max number of output tokens.
 * @return Return token count (>=0) on success, negative value on error.
 */
typedef int (*LLMTokenizerCallback)(void* userdata, const char* text, int32_t text_len, int32_t* tokens, int32_t n_tokens_max);

/**
 * @struct RKLLMExtendParam
 * @brief The extend parameters for configuring an LLM instance.
 */
typedef struct {
    int32_t      base_domain_id;        /**< base_domain_id */
    int8_t       embed_flash;           /**< Indicates whether to query word embedding vectors from flash memory (1) or not (0). */
    int8_t       enabled_cpus_num;      /**< Number of CPUs enabled for inference. */
    uint32_t     enabled_cpus_mask;     /**< Bitmask indicating which CPUs to enable for inference. */
    uint8_t      n_batch;               /**< Number of input samples processed concurrently in one forward pass. Set to >1 to enable batched inference. Default is 1. */
    int8_t       use_cross_attn;        /**< Whether to enable cross attention (1 to enable, 0 to disable). */
    /** Optional logical CPU IDs in worker order. All zeros select CPUs in ascending ID order.
     *  Otherwise list each CPU in enabled_cpus_mask once in the first enabled_cpus_num
     *  entries and leave the rest zero. Use IDs such as {4, 5, 2, 3}. CPUx constants are mask bits. */
    uint8_t      enabled_cpus_order[8];
    uint8_t      reserved[96];          /**< reserved */
} RKLLMExtendParam;

/**
 * @struct RKLLMParam
 * @brief Defines the parameters for configuring an LLM instance.
 */
typedef struct {
    const char* model_path;         /**< Path to the model file. */
    int32_t max_context_len;        /**< Maximum number of tokens in the context window. */
    int32_t max_new_tokens;         /**< Maximum number of new tokens to generate. */
    int32_t top_k;                  /**< Top-K sampling parameter for token generation. */
    int32_t n_keep;                 /** number of kv cache to keep at the beginning when shifting context window */
    float top_p;                    /**< Top-P (nucleus) sampling parameter. */
    float temperature;              /**< Sampling temperature, affecting the randomness of token selection. */
    float repeat_penalty;           /**< Penalty for repeating tokens in generation. */
    float frequency_penalty;        /**< Penalizes frequent tokens during generation. */
    float presence_penalty;         /**< Penalizes tokens based on their presence in the input. */
    int32_t mirostat;               /**< Mirostat sampling strategy flag (0 to disable). */
    float mirostat_tau;             /**< Tau parameter for Mirostat sampling. */
    float mirostat_eta;             /**< Eta parameter for Mirostat sampling. */
    bool skip_special_token;        /**< Whether to skip special tokens during generation. */
    bool ignore_eos_token;          /**< Whether to ignore the end-of-sequence token (true to ignore, false to consider). */
    bool is_async;                  /**< Whether to run inference asynchronously. */
    RKLLMExtendParam extend_param; /**< Extend parameters. */
} RKLLMParam;

/**
 * @struct RKLLMLoraAdapter
 * @brief Defines parameters for a Lora adapter used in model fine-tuning.
 */
typedef struct {
    const char* lora_adapter_path; /**< Path to the Lora adapter file. */
    const char* lora_adapter_name; /**< Name of the Lora adapter. */
    float scale;                   /**< Scaling factor for applying the Lora adapter. */
} RKLLMLoraAdapter;

/**
 * @struct RKLLMEmbedInput
 * @brief Represents an embedding input to the LLM.
 */
typedef struct {
    float* embed;      /**< Pointer to the embedding vector (of size n_tokens * n_embed). */
    size_t n_tokens;   /**< Number of tokens represented in the embedding. */
} RKLLMEmbedInput;

/**
 * @struct RKLLMTokenInput
 * @brief Represents token input to the LLM.
 */
typedef struct {
    int32_t* input_ids; /**< Array of token IDs. */
    size_t n_tokens;    /**< Number of tokens in the input. */
} RKLLMTokenInput;

/**
 * @struct RKLLMMultiModalInput
 * @brief Represents multimodal input (e.g., text and image).
 */
typedef struct {
    char* prompt;                  /**< Text prompt input. */
    struct {
        float* image_embed;        /**< Embedding of the image (size: n_image * n_image_tokens * embedding_dim * sizeof(float32)). */
        size_t n_image_tokens;     /**< Number of image tokens. */
        size_t n_image;            /**< Number of images. */
        const char* image_start;   /**< Start tag for image in multimodal input. */
        const char* image_end;     /**< End tag for image in multimodal input. */
        const char* image_content; /**< Content tag for image in multimodal input. */
        size_t image_width;        /**< Width of image. */
        size_t image_height;       /**< Height of image. */
    } image;
    struct {
        float* video_embed;        /**< Embedding of the video (size: n_video * n_frame_per_video * n_frame_tokens * embedding_dim * sizeof(float32)). */
        size_t n_frame_tokens;     /**< Number of frame tokens. */
        size_t n_frame_per_video;  /**< Number of frames per video. */
        size_t n_video;            /**< Number of video. */
        const char* video_start;   /**< Start tag for video in multimodal input. */
        const char* video_end;     /**< End tag for video in multimodal input. */
        const char* video_content; /**< Content tag for video in multimodal input. */
        size_t frame_width;        /**< Width of frame. */
        size_t frame_height;       /**< Height of frame. */
    } video;
    struct {
        float*    audio_embed;    /**< Embedding of the audio (size: n_audio * n_audio_tokens * embedding_dim * sizeof(float32)). */
        size_t    n_audio_tokens; /**< Number of audio tokens. */
        size_t    n_audio;        /**< Number of audio. */
        const char* audio_start;    /**< Start tag for audio in multimodal input. */
        const char* audio_end;      /**< End tag for audio in multimodal input. */
        const char* audio_content;  /**< Content tag for audio in multimodal input. */
    } audio;
} RKLLMMultiModalInput;

/**
 * @struct RKLLMInput
 * @brief Represents different types of input to the LLM via a union.
 */
typedef struct {
    const char* role;          /**< Message role: "user" (user input), "tool" (function result) */
    bool enable_thinking;      /**< Controls whether "thinking mode" is enabled for the Qwen3 model. */
    RKLLMInputType input_type; /**< Specifies the type of input provided (e.g., prompt, token, embed, multimodal). */
    union {
        const char* prompt_input;               /**< Text prompt input if input_type is RKLLM_INPUT_PROMPT. */
        RKLLMEmbedInput embed_input;            /**< Embedding input if input_type is RKLLM_INPUT_EMBED. */
        RKLLMTokenInput token_input;            /**< Token input if input_type is RKLLM_INPUT_TOKEN. */
        RKLLMMultiModalInput multimodal_input;  /**< Multimodal input if input_type is RKLLM_INPUT_MULTIMODAL. */
    };
    /** Optional nonnegative RoPE positions for the complete input after tokenization,
     * chat templating and media expansion. NULL with n_position_ids == 0 uses
     * automatic positions. Normal/NeoX/GLM RoPE uses [n_tokens]; MRoPE (including
     * interleaved MRoPE) accepts [n_tokens] broadcast to T/H/W, or axis-major
     * [3][n_tokens]. KV/cache positions are generated separately by the runtime.
     * Generation continues at max(position_ids) + 1. Initialize RKLLMInput to zero.
     * rkllm_run_async copies this array before returning.
     * External positions disable automatic prefix cache reuse/sharing; prompt
     * caches containing external positions cannot be saved.
     */
    const int32_t* position_ids;
    size_t n_position_ids; /**< Total number of int32_t elements in position_ids. */
} RKLLMInput;

/**
 * @struct RKLLMLoraParam
 * @brief Structure defining parameters for Lora adapters.
 */
typedef struct {
    const char* lora_adapter_name; /**< Name of the Lora adapter. */
} RKLLMLoraParam;

/**
 * @struct RKLLMPromptCacheParam
 * @brief Save prompt state to a file for later use with rkllm_load_prompt_cache().
 *
 * For supported single-sequence linear-attention requests with keep_history = 0,
 * the file can contain a shorter prefix ending at a prefill boundary. The current
 * request processes the full prompt. A later request that reuses the prefix
 * processes the remaining input.
 */
typedef struct {
    int save_prompt_cache;          /**< Set to 1 to save the prompt cache, or 0 to disable saving. */
    const char* prompt_cache_path;  /**< Output file path. NULL selects ./prompt_cache.bin. */
} RKLLMPromptCacheParam;

/**
 * @struct RKLLMCrossAttnParam
 * @brief Structure holding parameters for cross-attention inference.
 *
 * This structure is used when performing cross-attention in the decoder.
 * It provides the encoder output (key/value caches), position indices,
 * and attention mask.
 *
 * - `encoder_k_cache` must be stored in contiguous memory with layout:
 *   [num_layers][num_tokens][num_kv_heads][head_dim]
 * - `encoder_v_cache` must be stored in contiguous memory with layout:
 *   [num_layers][num_kv_heads][head_dim][num_tokens]
 */
typedef struct {
    float* encoder_k_cache;   /**< Pointer to encoder key cache (size: num_layers * num_tokens * num_kv_heads * head_dim). */
    float* encoder_v_cache;   /**< Pointer to encoder value cache (size: num_layers * num_kv_heads * head_dim * num_tokens). */
    float* encoder_mask;      /**< Pointer to encoder attention mask (array of size num_tokens). */
    int32_t* encoder_pos;     /**< Pointer to encoder token positions (array of size num_tokens). */
    int num_tokens;           /**< Number of tokens in the encoder sequence. */
} RKLLMCrossAttnParam;

typedef struct {
  int32_t top_k;           /**< Top-K sampling parameter for token generation. */
  float top_p;             /**< Top-P (nucleus) sampling parameter. */
  float temperature;       /**< Sampling temperature, affecting the randomness of token selection. */
  float repeat_penalty;    /**< Penalty for repeating tokens in generation. */
  float frequency_penalty; /**< Penalizes frequent tokens during generation. */
  float presence_penalty;  /**< Penalizes tokens based on their presence in the input. */
  int32_t mirostat;        /**< Mirostat sampling strategy flag (0 to disable). */
  float mirostat_tau;      /**< Tau parameter for Mirostat sampling. */
  float mirostat_eta;      /**< Eta parameter for Mirostat sampling. */
} RKLLMSamplingParam;

/**
 * @struct RKLLMCheckpointParam
 * @brief Reuse a matching prompt prefix on the same handle using in-memory checkpoints.
 *
 * Applies to supported single-sequence linear-attention requests with keep_history = 0.
 * Positions count processed tokens after expanding image, audio and video inputs.
 * After alignment, the first candidate is checkpoint_start_pos + checkpoint_interval.
 * Further candidates occur every checkpoint_interval tokens, strictly before the
 * runtime context limit.
 */
typedef struct {
    int64_t checkpoint_start_pos;   /**< Token offset. Clamped to [0, context length], then rounded down to a multiple of 128. */
    int64_t checkpoint_interval;    /**< Token interval. Capped at the context length and rounded down to a multiple of 128 (minimum 128). */
    int64_t max_checkpoint_count;   /**< Maximum checkpoints to keep, capped by available positions. Zero or negative disables checkpointing. */
    bool checkpoint_tail_overwrite; /**< When all slots are full, set to true to update only the last slot, or false to keep all slots fixed. */
} RKLLMCheckpointParam;

/**
 * @struct RKLLMInferParam
 * @brief Per-request inference parameters. Zero-initialize this structure before setting fields.
 */
typedef struct {
    RKLLMInferMode mode;                        /**< Inference mode (e.g., generate or get last hidden layer). */
    RKLLMLoraParam* lora_params;                /**< Pointer to Lora adapter parameters. */
    RKLLMPromptCacheParam* prompt_cache_params; /**< Optional file-save settings for this request. */
    RKLLMSamplingParam* sampling_params;        /**< Pointer to sampling parameters. If set, overrides the sampling params from RKLLMParam for this run. */
    RKLLMCheckpointParam* save_checkpoint;      /**< Optional in-memory checkpoint policy. NULL disables checkpoint-based prefix reuse. */
    int keep_history;                           /**< Set to 1 to continue the conversation, or 0 for an independent request. */
    int32_t max_new_tokens;                     /**< Maximum number of new tokens to generate. It will replace the value set in RKLLMParam during init. Set to <=0 to use the init value. */
} RKLLMInferParam;

/**
 * @struct RKLLMResultLastHiddenLayer
 * @brief Structure to hold the hidden states from the last layer.
 */
typedef struct {
    const float* hidden_states; /**< Pointer to the hidden states (of size num_tokens * embd_size). */
    int embd_size;              /**< Size of the embedding vector. */
    int num_tokens;             /**< Number of tokens for which hidden states are stored. */
} RKLLMResultLastHiddenLayer;

/**
 * @struct RKLLMResultLogits
 * @brief Structure to hold the logits.
 */
typedef struct {
    const float* logits;        /**< Pointer to the logits (of size num_tokens * vocab_size). */
    int vocab_size;             /**< Size of the vocab. */
    int num_tokens;             /**< Number of tokens for which logits are stored. */
} RKLLMResultLogits;

/**
 * @struct RKLLMPerfStat
 * @brief Structure to hold performance statistics for prefill and generate stages.
 */
typedef struct {
    float prefill_time_ms;      /**< Total time taken for the prefill stage in milliseconds. */
    int prefill_tokens;         /**< Number of tokens processed during the prefill stage. */
    float generate_time_ms;     /**< Total time taken for the generate stage in milliseconds. */
    int generate_tokens;        /**< Number of tokens processed during the generate stage. */
    float memory_usage_mb;      /**< VmHWM resident memory usage during inference, in megabytes. */
} RKLLMPerfStat;

/**
 * @struct RKLLMResult
 * @brief Structure to represent the result of LLM inference.
 */
typedef struct {
    const char* text;                             /**< Generated text result. */
    int32_t token_id;                             /**< ID of the generated token. */
    RKLLMResultLastHiddenLayer last_hidden_layer; /**< Hidden states of the last layer (if requested). */
    RKLLMResultLogits logits;                     /**< Model output logits. */
    RKLLMPerfStat perf;                          /**< Pointer to performance statistics (prefill and generate). */
} RKLLMResult;

/**
 * @typedef LLMResultCallback
 * @brief Callback function to handle LLM results.
 * @param result Pointer to the LLM result.
 * @param userdata Pointer to user data for the callback.
 * @param state State of the LLM call (e.g., finished, error).
 * @return int Return value indicating the handling status:
 *         - 0: Continue inference normally.
 *         - 1: Pause inference. If the user wants to modify or intervene in the result (e.g., editing output, injecting new prompt),
 *              return 1 to suspend the current inference. Later, call `rkllm_run` with updated content to resume inference.
 *         - 2: Release the current output buffer. This is useful when the current output is no longer needed and the user wants to 
 *              reclaim memory immediately, especially when using RKLLM_INFER_GET_LAST_HIDDEN_LAYER or RKLLM_INFER_GET_LOGITS modes. 
 *              In these modes, the output buffer may occupy a significant amount of memory, particularly for large vocabularies.
 */
typedef int(*LLMResultCallback)(RKLLMResult* result, void* userdata, LLMCallState state);

/**
 * @struct RKLLMCallback
 * @brief Structure to hold callback functions for LLM operations.
 */
typedef struct
{
    LLMResultCallback result_callback;   /**< Callback for results returned by the LLM. */
    void*             result_userdata;   /**< Userdata for LLMResultCallback. */

    LLMTokenizerCallback tokenizer_callback; /**< Optional: required when model has no internal tokenizer. */
    void*                tokenizer_userdata; /**< Userdata for LLMTokenizerCallback. */

    LLMGetEmbedCallback embed_callback;  /**< Optional: Only required when model has no internal embedding layer. */
    void*               embed_userdata;  /**< Userdata for LLMGetEmbedCallback. */

} RKLLMCallback;

/**
 * @brief Creates a default RKLLMParam structure with preset values.
 * @return A default RKLLMParam structure.
 */
RKLLMParam rkllm_createDefaultParam();

/**
 * @brief Initializes the LLM with the given parameters.
 * @param handle Pointer to the LLM handle.
 * @param param Configuration parameters for the LLM.
 * @param callback Pointer to callback structure for LLM events.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_init(LLMHandle* handle, RKLLMParam* param, RKLLMCallback* callback);

/**
 * @brief Loads a Lora adapter into the LLM.
 * @param handle LLM handle.
 * @param lora_adapter Pointer to the Lora adapter structure.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_load_lora(LLMHandle handle, RKLLMLoraAdapter* lora_adapter);

/**
 * @brief Load a saved prompt prefix for reuse by the next inference request if its input matches.
 * @param handle LLM handle.
 * @param prompt_cache_path Path to the prompt cache file.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_load_prompt_cache(LLMHandle handle, const char* prompt_cache_path);

/**
 * @brief Releases the prompt cache from memory.
 * @param handle LLM handle.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_release_prompt_cache(LLMHandle handle);

/**
 * @brief Destroys the LLM instance and releases resources.
 * @param handle LLM handle.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_destroy(LLMHandle handle);

/**
 * @brief Runs an LLM inference task synchronously.
 * @param handle LLM handle.
 * @param rkllm_input Input data for the LLM.
 * @param rkllm_infer_params Parameters for the inference task.
 * @param userdata Pointer to userdata for the result callback.
 *        If userdata is not NULL, it will be used preferentially.
 *        Otherwise, result_userdata will be used as fallback.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_run(LLMHandle handle, RKLLMInput* rkllm_input, RKLLMInferParam* rkllm_infer_params, void* userdata);

/**
 * @brief Runs an LLM inference task asynchronously.
 * @param handle LLM handle.
 * @param rkllm_input Input data for the LLM.
 * @param rkllm_infer_params Parameters for the inference task.
 * @param userdata Pointer to userdata for the result callback.
 *        If userdata is not NULL, it will be used preferentially.
 *        Otherwise, result_userdata will be used as fallback.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_run_async(LLMHandle handle, RKLLMInput* rkllm_input, RKLLMInferParam* rkllm_infer_params, void* userdata);

/**
 * @brief Aborts an ongoing LLM task.
 * @param handle LLM handle.
 * @return Status code (0 for success, non-zero for failure).
 */
int rkllm_abort(LLMHandle handle);

/**
 * @brief Checks if an LLM task is currently running.
 * @param handle LLM handle.
 * @return Status code (1 if a task is running).
 */
int rkllm_is_running(LLMHandle handle);

/**
 * @brief Clear the key-value cache for a given LLM handle.
 * 
 * This function is used to clear part or all of the KV cache.
 *
 * @param handle LLM handle.
 * @param keep_system_prompt Flag indicating whether to retain the system prompt in the cache (1 to retain, 0 to clear).
 *                           This flag is ignored if a specific range [start_pos, end_pos) is provided.
 * @param start_pos Array of start positions (inclusive) of the KV cache ranges to clear, one per batch.
 * @param end_pos   Array of end positions (exclusive) of the KV cache ranges to clear, one per batch.
 *                  If both start_pos and end_pos are set to nullptr, the entire cache will be cleared and keep_system_prompt will take effect,
 *                  If start_pos[i] < end_pos[i], only the specified range will be cleared, and keep_system_prompt will be ignored.
 * @note: start_pos or end_pos is only valid when keep_history == 0 and the generation has been paused by returning 1 in the callback
 * @return Status code (0 if cache was cleared successfully, non-zero otherwise).
 */ 
int rkllm_clear_kv_cache(LLMHandle handle, int keep_system_prompt, int* start_pos, int* end_pos);

/**
 * @brief Get the current size of the key-value cache for a given LLM handle.
 *
 * This function returns the total number of positions currently stored in the model's KV cache.
 * 
 * @param handle LLM handle.
 * @param cache_sizes Pointer to an array where the per-batch cache sizes will be stored.
 *                    The array must be preallocated with space for `n_batch` elements.
 */
int rkllm_get_kv_cache_size(LLMHandle handle, int* cache_sizes);

/**  
 * @brief Sets the chat template for the LLM, including system prompt, prefix, and postfix.  
 *  
 * This function allows you to customize the chat template by providing a system prompt, a prompt prefix, and a prompt postfix.  
 * The system prompt is typically used to define the behavior or context of the language model,  
 * while the prefix and postfix are used to format the user input and output respectively.  
 *  
 * @param handle LLM handle.  
 * @param system_prompt The system prompt that defines the context or behavior of the language model.  
 * @param prompt_prefix The prefix added before the user input in the chat.  
 * @param prompt_postfix The postfix added after the user input in the chat.  
 *  
 * @return Status code (0 if the template was set successfully, non-zero for errors).  
 */
int rkllm_set_chat_template(LLMHandle handle, const char* system_prompt, const char* prompt_prefix, const char* prompt_postfix);

/**
 * @brief Sets the function calling configuration for the LLM, including system prompt, tool definitions, and tool response token.
 *
 * @param handle LLM handle.
 * @param system_prompt The system prompt that defines the context or behavior of the language model.
 * @param tools A JSON-formatted string that defines the available functions, including their names, descriptions, and parameters.
 * @param tool_response_str A unique tag used to identify function call results within a conversation. It acts as the marker tag, 
 *                          allowing tokenizer to recognize tool outputs separately from normal dialogue turns.
 * @return Status code (0 if the configuration was set successfully, non-zero for errors).
 */
int rkllm_set_function_tools(LLMHandle handle, const char* system_prompt, const char* tools, const char* tool_response_str);

/**
 * @brief Sets the cross-attention parameters for the LLM decoder.
 *
 * @param handle LLM handle.
 * @param cross_attn_params Pointer to the structure containing encoder-related input data 
 *                          used for cross-attention (see RKLLMCrossAttnParam for details).
 *
 * @return Status code (0 if the parameters were set successfully, non-zero for errors).
 */
int rkllm_set_cross_attn_params(LLMHandle handle, RKLLMCrossAttnParam* cross_attn_params);

#ifdef __cplusplus
}
#endif

#endif
