# Changelog

All notable changes to the Niutonian GLM-4.6V ComfyUI Nodes project will be documented in this file.

## [0.1] - 2026-01-05

### Added
- Initial release of Niutonian GLM-4.6V ComfyUI nodes
- **Niutonian GLM46VLoader**: Memory-optimized model loader with 4-bit/8-bit quantization support
- **Niutonian GLM46VDescriber**: Image description using GLM-4.6V vision model
- **Niutonian GLM46VAgenticSampler**: Advanced KSampler with GLM-4.6V verification
- **Niutonian GLM46VPromptGenerator**: Intelligent prompt generator with multiple modes
- Memory optimization strategies for low VRAM systems
- ComfyUI temp directory integration
- Comprehensive error handling and validation
- Professional Niutonian branding throughout

### Features
- 4-bit and 8-bit quantization support via bitsandbytes
- Automatic CUDA memory management
- Multiple prompt generation modes (create_from_image, refine_prompt, creative_variations, style_transfer)
- Style selection and detail level controls
- Graceful error recovery with helpful messages
- Temp file cleanup and proper resource management

### Requirements
- Python 3.8+
- PyTorch 2.0+
- transformers 5.0.0rc0+
- bitsandbytes 0.41.0+
- CUDA-capable GPU (8GB+ VRAM with quantization)