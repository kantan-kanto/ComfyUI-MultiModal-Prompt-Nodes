# Changelog

All notable changes to ComfyUI-MultiModal-Prompt-Nodes will be documented in this file.


## [Unreleased]


## [1.0.17] - 2026-12-05

- Added support for Qwen4 local GGUF models (for example Qwen4-35B-A3B)
  - Detects Qwen4 from filenames containing `qwen4` and auto-detects a matching `mmproj-Qwen4-*` file
  - Vision mode uses `GenericMTMDChatHandler` with the chat template embedded in the GGUF; requires a JamePeng `llama-cpp-python` build that supports Qwen4, such as 0.4.10
  - Turns thinking off in both Vision and text-only mode
- Fixed Qwen3.5/3.6/3.8 local models thinking in text-only mode (no image, or the Chinese normalization pass); thinking is now off there as in Vision mode
- Fixed a leading `增强提示词：` (or `Enhanced Prompt:`) heading left in the output after the output-language correction pass
- Split GGUF models (`-00001-of-0000N.gguf`) now appear once in the local model list; selecting a later part used to fail


## [1.0.16] - 2026-08-22

- Added support for Qwen3.8 local GGUF models
  - Added Qwen3.8 filename detection (`qwen38` / `qwen3.8`) without confusing Qwen3-8B model names
  - Routed Qwen3.8 vision models through the existing `Qwen35ChatHandler` path
  - Added Qwen3.8 mmproj auto-detection, requirement messages, and regression tests
  - Preserved the existing non-thinking generation behavior

- Updated Qwen cloud API model support
  - Added `qwen3.8-max`, `qwen3.8-2.4t-a95b`, Qwen3.7 Flash, and the vision-capable June 8 Qwen3.7 Max snapshot
  - Routes multimodal model families through the DashScope multimodal endpoint even for text-only prompts
  - Keeps the Qwen Image-Edit and Wan Image-to-Video model filters synchronized with the API vision model registry
  - Requests JSON Object output for Qwen Image-Edit prompt rewriting so structured responses can be parsed reliably
  - Keeps `qwen3.7-plus` as the default and explicitly disables thinking for supported prompt-rewriting models
  - Removed models retired on May 13, 2026 and corrected the October 10, 2026 retirement notices for `qwen-vl-max`, `qwen-vl-plus`, and `qwen-turbo`
  - Keeps the active `qwen-plus` and `qwen-max` model IDs selectable without retirement warnings
  - Centralized Qwen API response text extraction across Qwen and Wan nodes


## [1.0.15] - 2026-07-31

- Improved output-language compliance for local GGUF prompt enhancement
  - Separated Japanese, Chinese, and English input detection from explicit `auto` / `en` / `zh` output-language resolution
  - Preserved explicit target-language selection as authoritative and resolved Japanese `auto` input to Chinese for the currently supported output languages
  - Moved concise output-language requirements after the user input so they remain the final instruction before generation
  - Removed the duplicated special-style system prompt from the user message while retaining it in the dedicated `system` role

- Added validated language correction without reducing first-pass enhancement quality
  - Validates English and Chinese outputs after the normal image-aware enhancement pass
  - Runs a single low-temperature, text-only correction pass only when the generated language does not match the resolved target language
  - Preserves quoted source literals through correction and rejects a correction that still uses the wrong language
  - Keeps the original image analysis, generation temperature, and enhancement result unchanged when the first-pass language is already valid

- Improved shared language handling and diagnostics
  - Added `prompt_language_utils.py` for script detection, target-language resolution, prompt construction, output validation, literal preservation, and correction-message construction
  - Reused the shared Han and Japanese script checks in `qwen_nodes.py`
  - Added logs for requested, detected, and resolved languages, first-pass validation, correction attempts, and the unmodified original prompt

- Added unit tests for language detection and resolution, prompt ordering, output validation, quoted-literal preservation, conditional correction, and correction failure handling

- Improved local GGUF model reuse and switching to reduce unnecessary mmproj initialization and peak memory usage
  - Resolves the intended vision handler configuration and checks the model cache before constructing a new handler
  - Unloads the previous model and handler before initializing the replacement configuration
  - Clears partial manager state after model-load failures while preserving the existing text-only fallback behavior

- Added unit tests for cached model reuse, model/mmproj/context switching order, text-only operation, handler fallback, and load-failure cleanup

- Fixed API key discovery for renamed installations and additional custom-node paths
  - Resolves `api_key.txt` relative to the module's actual installation directory instead of assuming the first registered `custom_nodes` path and a fixed repository name
  - Shares the same path-resolution behavior across Qwen and Wan API nodes

- Fixed Qwen-Image quality suffix formatting
  - Joins enhanced prompts and quality suffixes with language-appropriate punctuation
  - Preserves existing English and Chinese sentence-ending punctuation without duplication

- Unified automatic language routing across cloud and local prompt rewriting
  - Uses shared Japanese, Chinese, and English detection for Qwen and Wan cloud paths
  - Routes kana-only Japanese `auto` input to Chinese consistently while preserving explicit `en` and `zh` selections
  - Passes the resolved language directly through Wan T2V/I2V API calls and Chinese correction passes instead of re-detecting modified prompts
  - Preserves direct-call compatibility by defaulting Wan's low-level T2V/I2V API helpers to shared automatic language detection

- Improved cloud API retry behavior for Qwen and Wan prompt rewriting
  - Retries only transient connection failures and HTTP 408, 425, 429, 500, 502, 503, and 504 responses
  - Fails immediately for authentication, request-validation, response-parsing, and other non-transient errors
  - Adds interruptible exponential backoff with jitter and `Retry-After` support
  - Retries each API request independently so a correction failure does not repeat a successful enhancement request
  - Caps the existing `max_retries` input at 10 total attempts per API operation and reports sanitized error metadata without response bodies


## [1.0.14] - 2026-06-16

- Fixed local Qwen GGUF vision handler initialization with recent JamePeng `llama-cpp-python` builds
  - Added runtime compatibility for MTMD handlers that expect `mmproj_path`
  - Preserved compatibility with older builds that still require `clip_model_path`
  - Prevents Qwen3-VL and Qwen3.5/3.6 local vision runs from falling back to text-only mode because of the handler keyword mismatch

- Improved mmproj logging
  - Reports the selected mmproj after manual selection or auto-detection for Qwen local vision models
  - Avoids printing `Using mmproj: None` for text-only paths


## [1.0.13] - 2026-06-06

- Updated Qwen cloud API model selection
  - Added Qwen3.7 API models, including `qwen3.7-plus`, `qwen3.7-max`, and their dated snapshots
  - Updated Qwen and Wan API defaults to `qwen3.7-plus`
  - Kept Qwen3.6 and legacy API models selectable for existing workflow compatibility

- Improved vision-only API model handling
  - Treats `qwen3.7-plus`, Qwen3.6, and `qwen-vl-*` as vision-capable API choices
  - Keeps text-only API models, such as `qwen3.7-max`, available for `Qwen-Image` and Wan Text-to-Video
  - Hides text-only API models in the UI when `Qwen-Image-Edit` or Wan Image-to-Video is selected, without automatically switching the selected model
  - Blocks invalid text-only API model selections in Qwen-Image-Edit and Wan Image-to-Video with clear ComfyUI execution-block messages instead of runtime tracebacks

- Improved maintainability
  - Centralized shared Qwen API model definitions used by Qwen and Wan prompt generator nodes

- Improved local generation cancellation
  - Watches ComfyUI interrupt requests during `llama-cpp-python` generation and calls `llm.abort()` when cancellation is requested
  - Propagates interrupted local Qwen, Wan, and Vision LLM runs as ComfyUI processing interrupts instead of wrapping them as regular runtime errors


## [1.0.12] - 2026-05-19

- Updated Qwen cloud API model selection
  - Prioritized Qwen3.6 API models, including `qwen3.6-plus` and `qwen3.6-flash`
  - Kept legacy Qwen API models selectable for existing workflow compatibility
  - Added UI deprecation notices that distinguish models announced offline since 2026-05-13 from models scheduled offline on 2026-07-13

- Improved API model handling
  - Normalized annotated UI model labels before sending requests to DashScope
  - Updated Qwen Image Edit API defaults to use `qwen3.6-plus`
  - Updated Wan I2V API validation to allow Qwen3.6 vision-capable models in addition to `qwen-vl-*` models

- Documentation
  - Documented the Qwen API model deprecation notice handling in README upgrade notes


## [1.0.11] - 2026-05-09

- Added support for Qwen3.6 local GGUF models
  - Added Qwen3.6 filename detection (`qwen36` / `qwen3.6`)
  - Routed Qwen3.6 through the existing `Qwen35ChatHandler` path
  - Updated Qwen3.5/3.6 mmproj requirement messages and logging
  - Set `image_min_tokens=1024` for Qwen3.5/3.6 chat handler initialization

- Improved local GGUF model discovery (`by @bongobongo2020`)
  - Added discovery of GGUF models in paths registered by ComfyUI through `extra_model_paths.yaml`
  - Uses `folder_paths.get_folder_paths("text_encoders")` and `folder_paths.get_folder_paths("llm")` when available
  - Preserves absolute paths for models stored outside the default ComfyUI `models` directory

- Improved mmproj auto-detection (`by @bongobongo2020`)
  - If no family-prefixed mmproj matches but the model directory contains exactly one `mmproj-*.gguf`, that file is used automatically
  - Ambiguous directories with multiple unmatched mmproj files still require manual selection

- Documentation
  - Updated README notes for extra model paths and mmproj fallback behavior


## [1.0.10] - 2026-04-02

- Added support for Qwen3.5 local GGUF models
  - Added Qwen3.5 model detection and proper handler selection (`Qwen35ChatHandler`)
  - Fixed incorrect fallback to `Qwen3VLChatHandler` for Qwen3.5 model names
  - Updated mmproj handling for Qwen3.5 (requirement checks and auto-detection flow)

- Improved post-run cleanup behavior for local model nodes
  - `VisionLLMNode`, `WanVideoPromptGenerator`, and `QwenImageEditPromptGenerator` now call `cleanup()` at the end of execution
  - Introduced `cleanup(finalize=False/True)` to separate regular unload from final teardown on process exit
  - Added safe manager re-initialization after cleanup for stable repeated runs


## [1.0.9] - 2026-03-15

- Expanded the search scope for local Qwen-family GGUF models

  - Added `models/text_encoders` and all subdirectories under both `models/LLM` and `models/text_encoders` to the search paths
  - Centralized model path resolution and mmproj resolution in `local_gguf_utils.py` to reduce duplicated logic

- Improved mmproj selection behavior
  - The UI now shows only mmproj files from the same directory as the selected GGUF model
  - When `mmproj = (Not required)` is selected, the node now explicitly switches to text-only mode to avoid unnecessary vision handler usage

- Strengthened the local prompt rewrite flow for Qwen and Wan
  - Added dedicated system prompts for `qwen_image`, `qwen_image_edit`, `wan_t2v`, and `wan_i2v`
  - Tightened prompt instructions to reduce verbose analysis-style responses and make it easier to return only the final prompt body
  - Added a second pass that preserves quoted text and normalizes the result to Simplified Chinese when Chinese output is requested but another language is returned

- Expanded Qwen Image Edit Prompt Generator
  - Made the `image` input optional so `Qwen-Image` can also be used for text-only prompt generation
  - Treated mmproj as not required when `Qwen-Image` is run locally without images
  - Increased local inference `max_tokens` and `n_ctx` to better support longer prompt generation
  
- Improved the robustness of Wan Video Prompt Generator
  - Added explicit validation errors when Image-to-Video is used without an input image

## [1.0.8] - 2026-02-09

- Fixed issue where `Qwen2.5-VL` were always loaded in text-only mode even when a valid mmproj file was specified.
  - Added vision chat handler support for `Qwen2.5-VL`
  - Enable vision mode automatically when supported model + mmproj are present

- Improved mmproj auto-detection logic
  - Auto-detect now selects mmproj files based on model family prefix (qwen2, qwen3) instead of arbitrary alphabetical fallback
  - Prevents incorrect mmproj selection when multiple mmproj files exist in the same directory

## [1.0.7] - 2026-01-26

### Fixed
- Fixed incorrect detection of Qwen3-VL when mmproj is set to (Not required).
  - Disabled automatic mmproj detection and prevented use of the VL handler in this case.
  - Updated GGUFModelManager.load_model and node-side mmproj interpretation to correctly respect (Not required).

## [1.0.6] - 2026-01-16

### Fixed
- Fixed an issue where incorrect **mmproj** could remain loaded when switching between Qwen3-VL GGUF models
  - Properly unload and reload GGUF models when model or mmproj changes
  - Prevent stale vision projectors from being reused across different Qwen3-VL models
- Improved **mmproj auto-detection** logic to avoid accidentally picking mmproj files from other models

### Changed
- Refined internal GGUF model lifecycle management for better stability when switching models (e.g. 8B ↔ 4B)
- Minor internal refactors to reduce state leakage in llama-cpp-python based vision models
- Improved README documentation for clarity and accuracy:
  - Clarified project scope as a **prompt generator for QwenImageEdit and Wan2.2**
  - Reorganized Credits and Dependencies to clearly separate derived works and external dependencies
  - Updated llama-cpp-python installation notes to reference the JamePeng fork documentation directly, avoiding incomplete or misleading installation instructions

### Added
- Added a `backends/` directory as a **structural placeholder**
  - This directory does not change behavior in v1.0.6
  - Reserved for future refactoring of Local GGUF and Cloud API backends without changing node interfaces

## [1.0.5] - 2026-01-13

### Removed
- General Prompt Rewriter (nodes.py) - Removed as it was unchanged from original ComfyUI-QwenPromptRewriter
  - Users should use the original ComfyUI-QwenPromptRewriter for this functionality

### Changed
- Updated documentation to reflect 3-node architecture
- Clarified project scope: focus on multimodal (vision + text) capabilities

## [1.0.4] - 2026-01-12

### Author
- kantan-kanto (https://github.com/kantan-kanto) - Initial development and release

### Added
- Initial release of ComfyUI-MultiModal-Prompt-Nodes
- Vision LLM Node: Local GGUF vision language model support
  - Qwen2.5-VL and Qwen3-VL compatibility
  - Multi-image input (batch support)
  - Multiple style presets (raw, default, detailed, concise, creative)
- Qwen Image Edit Prompt Generator: Image editing prompt generation
  - Dynamic model selection (local GGUF + cloud API)
  - Manual mmproj selection for Qwen3-VL
  - Multi-image support via image2/image3 inputs
- Wan Video Prompt Generator: Video generation prompt optimization
  - Text-to-Video and Image-to-Video task support
  - Local Qwen3-VL integration
  - Wan2.2-specific prompt templates

### Technical Details
- GPL-3.0 license (due to llama-cpp-python dependency)
- Unified category: `multimodal/prompt`
- Python 3.10+ support
- Comprehensive error handling and user feedback
