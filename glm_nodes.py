import os
import sys
import torch
import numpy as np
from PIL import Image
import tempfile
import time
import gc
import folder_paths

__version__ = "0.1"

# Add ComfyUI path for imports
comfy_path = os.path.dirname(folder_paths.__file__)
sys.path.append(comfy_path)

def get_comfyui_temp_dir():
    """Get ComfyUI's managed temp directory"""
    return folder_paths.get_temp_directory()

class GLM46VLoader:
    """Load GLM-4.6V-Flash model with memory optimizations."""
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "torch_dtype": (["auto", "bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "low_cpu_mem_usage": ("BOOLEAN", {"default": True}),
                "load_in_8bit": ("BOOLEAN", {"default": False}),
                "load_in_4bit": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("GLM_MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "Niutonian GLM-4.6V"

    def load_model(self, device, torch_dtype, low_cpu_mem_usage, load_in_8bit, load_in_4bit):
        try:
            # Clear CUDA cache before loading
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                print(f"CUDA memory before loading: {allocated:.2f}GB / {reserved:.2f}GB")
            
            from transformers import Glm4vForConditionalGeneration, AutoProcessor
            import transformers
            
            print(f"Loading GLM-4.6V-Flash from zai-org/GLM-4.6V-Flash...")
            print(f"Device: {device}, Dtype: {torch_dtype}, Low CPU mem: {low_cpu_mem_usage}")
            print(f"Quantization - 8bit: {load_in_8bit}, 4bit: {load_in_4bit}")
            
            # Determine device mapping
            if device == "auto":
                if torch.cuda.is_available():
                    device_map = "sequential"
                else:
                    device_map = "cpu"
            else:
                device_map = device
            
            # Set dtype
            if torch_dtype == "auto":
                dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            elif torch_dtype == "bfloat16":
                dtype = torch.bfloat16
            elif torch_dtype == "float16":
                dtype = torch.float16
            else:
                dtype = torch.float32
            
            # Memory optimization settings
            model_kwargs = {
                "device_map": device_map,
                "torch_dtype": dtype,
                "low_cpu_mem_usage": low_cpu_mem_usage,
                "trust_remote_code": True,
            }
            
            # Add quantization if requested
            if load_in_4bit:
                print("Using 4-bit quantization")
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
                model_kwargs["quantization_config"] = quantization_config
            elif load_in_8bit:
                print("Using 8-bit quantization")
                model_kwargs["load_in_8bit"] = True
            
            # Set max memory per GPU (reserve some for other operations)
            if torch.cuda.is_available() and device != "cpu":
                max_memory = {}
                for i in range(torch.cuda.device_count()):
                    # Reserve 15% of VRAM for other operations
                    total_memory = torch.cuda.get_device_properties(i).total_memory
                    max_memory[i] = f"{int(total_memory * 0.85 / 1024**3)}GB"
                    print(f"Setting max memory per GPU: {max_memory}")
                model_kwargs["max_memory"] = max_memory
            
            # Load model
            model = Glm4vForConditionalGeneration.from_pretrained(
                "zai-org/GLM-4.6V-Flash",
                **model_kwargs
            )
            
            # Load processor
            processor = AutoProcessor.from_pretrained(
                "zai-org/GLM-4.6V-Flash",
                trust_remote_code=True
            )
            
            print("GLM-4.6V-Flash loaded successfully!")
            
            # Print memory usage after loading
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                print(f"CUDA memory after loading: {allocated:.2f}GB / {reserved:.2f}GB")
            
            return ({"model": model, "processor": processor},)
            
        except torch.cuda.OutOfMemoryError as e:
            # Clear cache and provide helpful error message
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            error_msg = f"""
CUDA Out of Memory Error!

Suggestions to fix:
1. Enable 4-bit quantization (load_in_4bit=True)
2. Enable 8-bit quantization (load_in_8bit=True) 
3. Use CPU device (slower but uses system RAM)
4. Close other GPU applications
5. Restart ComfyUI to clear GPU memory

Original error: {str(e)}
"""
            raise RuntimeError(error_msg)
        
        except Exception as e:
            error_msg = f"Error loading GLM-4.6V model: {str(e)}"
            print(error_msg)
            raise RuntimeError(error_msg)


class GLM46VDescriber:
    """Describe images using GLM-4.6V vision model."""
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "glm_model": ("GLM_MODEL",),
                "image": ("IMAGE",),
                "user_prompt": ("STRING", {"multiline": True, "default": "Describe this image in detail."}),
                "max_tokens": ("INT", {"default": 1024, "min": 64, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("output_text", "raw_output")
    FUNCTION = "describe_image"
    CATEGORY = "Niutonian GLM-4.6V"

    def describe_image(self, glm_model, image, user_prompt, max_tokens, temperature):
        model = glm_model["model"]
        processor = glm_model["processor"]
        
        # Clear CUDA cache before inference
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        comfyui_temp = get_comfyui_temp_dir()
        temp_image_path = None
        
        try:
            # Convert tensor to PIL Image and save temporarily
            img_tensor = image[0]  # Get first image from batch
            img_array = (255.0 * img_tensor.detach().cpu().numpy()).clip(0, 255).astype(np.uint8)
            pil_image = Image.fromarray(img_array)
            
            # Create unique temp filename
            temp_image_path = os.path.join(comfyui_temp, f"glm46v_temp_{int(time.time())}_{os.getpid()}.png")
            pil_image.save(temp_image_path, 'PNG')
            
            print(f"GLM-4.6V Describer: Processing image, size: {pil_image.size}")
            
            # Prepare messages for GLM-4.6V
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "url": temp_image_path},
                    {"type": "text", "text": user_prompt},
                ],
            }]
            
            # Apply chat template and tokenize
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            if inputs is None:
                return ("Error: Failed to process inputs", "Error: Input processing failed")
            
            # Check if image was processed correctly
            if "pixel_values" not in inputs:
                return ("Error: Image not processed correctly", "Error: No pixel values found in inputs")
            
            # Move inputs to model device
            device = next(model.parameters()).device
            processed_inputs = {}
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    processed_inputs[k] = v.to(device)
                else:
                    processed_inputs[k] = v
            
            # Remove token_type_ids if present (not needed for generation)
            processed_inputs.pop("token_type_ids", None)
            
            print(f"Prompt text: {str(processed_inputs.get('input_ids', 'N/A'))[:100]}...")
            
            # Generate response
            with torch.no_grad():
                # Get tokenizer for pad_token_id
                tokenizer = getattr(processor, "tokenizer", None)
                pad_token_id = None
                if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
                    pad_token_id = tokenizer.eos_token_id
                
                generated_ids = model.generate(
                    **processed_inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=pad_token_id,
                    use_cache=True,
                )
            
            if generated_ids is None or len(generated_ids) == 0:
                return ("Error: Generation failed", "Error: No output generated")
            
            # Decode the generated tokens
            input_len = processed_inputs["input_ids"].shape[1]
            seq = generated_ids[0]
            
            if seq.shape[0] <= input_len:
                raw_output = ""
            else:
                # Extract only the new tokens
                out_tokens = seq[input_len:-1] if seq.shape[0] > (input_len + 1) else seq[input_len:]
                if out_tokens is None or out_tokens.numel() == 0:
                    raw_output = ""
                else:
                    if tokenizer is not None:
                        raw_output = tokenizer.decode(out_tokens, skip_special_tokens=False)
                    else:
                        raw_output = processor.decode(out_tokens, skip_special_tokens=False)
            
            # Clean up the output by removing thinking tags
            output_text = self._strip_thinking_tags(raw_output)
            
            # Clean up tensors
            del generated_ids, processed_inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            print(f"✓ GLM-4.6V description generated successfully: {len(output_text)} characters")
            
            return (output_text, raw_output)
        
        except torch.cuda.OutOfMemoryError as e:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            error_msg = f"CUDA Out of Memory during inference. Try reducing max_tokens or using quantization. Error: {str(e)}"
            return (f"Error: {error_msg}", f"Error: {error_msg}")
        except Exception as e:
            error_msg = f"Error during inference: {str(e)}"
            return (f"Error: {error_msg}", f"Error: {error_msg}")
        finally:
            # Clean up temp file
            if temp_image_path and os.path.exists(temp_image_path):
                try:
                    os.unlink(temp_image_path)
                    print(f"GLM-4.6V Describer: Cleaned up temp file")
                except Exception as cleanup_error:
                    print(f"Warning: Failed to cleanup temp file: {cleanup_error}")

    def _strip_thinking_tags(self, text):
        """Remove <think>...</think> tags and their content from output."""
        import re
        # Remove thinking tags and their content
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        # Clean up extra whitespace
        cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned.strip())
        return cleaned


class GLM46VAgenticSampler:
    """Advanced KSampler that uses GLM-4.6V to verify generated images match the prompt."""
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "glm_model": ("GLM_MODEL",),
                "vae": ("VAE",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step":0.1, "round": 0.01}),
                "sampler_name": (["euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "ddim", "uni_pc", "uni_pc_bh2"], {"default": "euler"}),
                "scheduler": (["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform"], {"default": "normal"}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "verification_prompt": ("STRING", {"multiline": True, "default": "Does this image match the description?"}),
                "max_retries": ("INT", {"default": 3, "min": 1, "max": 10}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("LATENT", "IMAGE", "BOOLEAN", "STRING")
    RETURN_NAMES = ("latent", "verified_image", "is_match", "summary")
    FUNCTION = "agentic_sample"
    CATEGORY = "Niutonian GLM-4.6V"

    def agentic_sample(self, model, glm_model, vae, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, verification_prompt, max_retries, denoise):
        import comfy.samplers
        import comfy.sample
        
        glm_model_obj = glm_model["model"]
        glm_processor = glm_model["processor"]
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        comfyui_temp = get_comfyui_temp_dir()
        current_seed = seed
        
        for attempt in range(max_retries + 1):
            temp_image_path = None
            try:
                print(f"Agentic Sampler: Attempt {attempt + 1}/{max_retries + 1} with seed {current_seed}")
                
                # Sample using KSampler
                latent_sample = comfy.sample.sample(
                    model, 
                    noise=comfy.sample.prepare_noise(latent_image["samples"], current_seed),
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    positive=positive,
                    negative=negative,
                    latent_image=latent_image["samples"],
                    denoise=denoise
                )
                
                if latent_sample is None:
                    print(f"Warning: KSampler returned None on attempt {attempt+1}")
                    current_seed += 1
                    continue
                
                # Decode latent to image
                try:
                    pixel_image = vae.decode(latent_sample)
                except Exception as vae_error:
                    print(f"Warning: VAE decode failed on attempt {attempt+1}: {vae_error}")
                    # Create fallback black image
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                
                # Validate pixel_image
                if pixel_image is None or not isinstance(pixel_image, torch.Tensor):
                    print(f"Warning: pixel_image is invalid, creating black image")
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                elif pixel_image.dim() != 4 or pixel_image.shape[0] == 0:
                    print(f"Warning: pixel_image has invalid shape {pixel_image.shape}, creating black image")
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                
                # Convert to PIL and save for GLM verification
                try:
                    img_array = (255.0 * pixel_image[0].detach().cpu().numpy()).clip(0, 255).astype(np.uint8)
                    pil_image = Image.fromarray(img_array)
                    temp_image_path = os.path.join(comfyui_temp, f"glm46v_verify_{int(time.time())}_{os.getpid()}_{attempt}.png")
                    pil_image.save(temp_image_path, 'PNG')
                except Exception as img_error:
                    print(f"Warning: Image conversion failed on attempt {attempt+1}: {img_error}")
                    # Return with fallback image
                    if pixel_image is None:
                        pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                    return ({"samples": latent_sample}, pixel_image, False, f"Image conversion failed: {img_error}")
                
                # Verify with GLM-4.6V
                try:
                    messages = [{
                        "role": "user",
                        "content": [
                            {"type": "image", "url": temp_image_path},
                            {"type": "text", "text": verification_prompt},
                        ],
                    }]
                    
                    inputs = glm_processor.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt"
                    )
                    
                    if inputs is None or "pixel_values" not in inputs:
                        print(f"Warning: GLM verification failed on attempt {attempt+1} - input processing failed")
                        analysis = "Verification failed - input processing error"
                        is_match = False
                    else:
                        # Move to device
                        device = next(glm_model_obj.parameters()).device
                        processed_inputs = {}
                        for k, v in inputs.items():
                            if isinstance(v, torch.Tensor):
                                processed_inputs[k] = v.to(device)
                            else:
                                processed_inputs[k] = v
                        processed_inputs.pop("token_type_ids", None)
                        
                        # Generate verification
                        with torch.no_grad():
                            tokenizer = getattr(glm_processor, "tokenizer", None)
                            pad_token_id = None
                            if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
                                pad_token_id = tokenizer.eos_token_id
                            
                            generated_ids = glm_model_obj.generate(
                                **processed_inputs,
                                max_new_tokens=256,
                                temperature=0.3,
                                do_sample=True,
                                pad_token_id=pad_token_id,
                                use_cache=True,
                            )
                        
                        # Decode response
                        if generated_ids is not None and len(generated_ids) > 0:
                            input_len = processed_inputs["input_ids"].shape[1]
                            seq = generated_ids[0]
                            if seq.shape[0] > input_len:
                                out_tokens = seq[input_len:-1] if seq.shape[0] > (input_len + 1) else seq[input_len:]
                                if tokenizer is not None:
                                    analysis = tokenizer.decode(out_tokens, skip_special_tokens=False)
                                else:
                                    analysis = glm_processor.decode(out_tokens, skip_special_tokens=False)
                            else:
                                analysis = "No response generated"
                        else:
                            analysis = "Generation failed"
                        
                        # Simple matching logic
                        analysis_lower = analysis.lower()
                        is_match = any(word in analysis_lower for word in ["yes", "match", "correct", "accurate", "good"])
                        
                        # Clean up verification tensors
                        del generated_ids, processed_inputs
                
                except Exception as verify_error:
                    print(f"Warning: GLM verification failed on attempt {attempt+1}: {verify_error}")
                    analysis = f"Verification error: {verify_error}"
                    is_match = False
                
                # Clean up temp file
                if temp_image_path and os.path.exists(temp_image_path):
                    try:
                        os.unlink(temp_image_path)
                    except Exception as cleanup_error:
                        print(f"Warning: Failed to cleanup temp file: {cleanup_error}")
                
                # Ensure we have valid returns
                if latent_sample is None:
                    latent_sample = latent_image["samples"]
                
                # Final validation of pixel_image
                if pixel_image is None or not isinstance(pixel_image, torch.Tensor):
                    print(f"Warning: pixel_image is invalid, creating black image")
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                elif pixel_image.dim() != 4 or pixel_image.shape[0] == 0:
                    print(f"Warning: pixel_image has invalid shape {pixel_image.shape}, creating black image")
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                
                if is_match:
                    return ({"samples": latent_sample}, pixel_image, True, f"Success on attempt {attempt+1}: {analysis}")
                
                # Prepare for next retry
                current_seed += 1
            
            except Exception as attempt_error:
                print(f"Error on attempt {attempt+1}: {attempt_error}")
                # Clean up temp file if it exists
                if temp_image_path and os.path.exists(temp_image_path):
                    try:
                        os.unlink(temp_image_path)
                    except:
                        pass
                
                # Ensure we have valid fallback values
                if 'latent_sample' not in locals() or latent_sample is None:
                    latent_sample = latent_image["samples"]
                if 'pixel_image' not in locals() or pixel_image is None:
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                
                # Final validation of pixel_image
                if pixel_image is None or not isinstance(pixel_image, torch.Tensor):
                    print(f"Warning: pixel_image is invalid, creating black image")
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                elif pixel_image.dim() != 4 or pixel_image.shape[0] == 0:
                    print(f"Warning: pixel_image has invalid shape {pixel_image.shape}, creating black image")
                    pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
                
                current_seed += 1
                continue
        
        # If we get here, all attempts failed - ensure we have valid returns
        if 'latent_sample' not in locals() or latent_sample is None:
            latent_sample = latent_image["samples"]
        if 'pixel_image' not in locals() or pixel_image is None:
            pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        if 'analysis' not in locals():
            analysis = "All attempts failed"
        
        # Final validation of pixel_image
        if pixel_image is None or not isinstance(pixel_image, torch.Tensor):
            print(f"Warning: pixel_image is invalid, creating black image")
            pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        elif pixel_image.dim() != 4 or pixel_image.shape[0] == 0:
            print(f"Warning: pixel_image has invalid shape {pixel_image.shape}, creating black image")
            pixel_image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        
        return ({"samples": latent_sample}, pixel_image, False, f"Failed after {max_retries+1} attempts. Last analysis: {analysis}")


class GLM46VPromptGenerator:
    """Intelligent prompt generator using GLM-4.6V vision model."""
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "glm_model": ("GLM_MODEL",),
                "mode": (["create_from_image", "refine_prompt", "creative_variations", "style_transfer"], {"default": "create_from_image"}),
                "base_prompt": ("STRING", {"multiline": True, "default": ""}),
                "style": (["photorealistic", "artistic", "cinematic", "anime", "fantasy", "sci-fi", "vintage", "minimalist", "abstract", "custom"], {"default": "photorealistic"}),
                "detail_level": (["basic", "detailed", "very_detailed", "ultra_detailed"], {"default": "detailed"}),
                "creativity": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.1}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 2048}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "negative_elements": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("positive_prompt", "negative_prompt", "analysis")
    FUNCTION = "generate_prompt"
    CATEGORY = "Niutonian GLM-4.6V"

    def _get_system_prompt(self, mode, style, detail_level):
        """Generate system prompt based on mode and parameters."""
        
        base_instructions = {
            "create_from_image": "You are an expert AI image prompt engineer. Analyze the provided image and create detailed, high-quality prompts for AI image generation.",
            "refine_prompt": "You are an expert prompt engineer. Take the provided prompt and enhance it to be more effective for AI image generation.",
            "creative_variations": "You are a creative prompt engineer. Generate creative variations and improvements of the provided prompt.",
            "style_transfer": "You are an expert in artistic styles. Adapt the provided prompt to match the specified artistic style while maintaining the core concept."
        }
        
        style_guides = {
            "photorealistic": "Focus on realistic photography terms: lighting, camera settings, lens types, composition rules.",
            "artistic": "Emphasize artistic techniques: brushstrokes, color palettes, artistic movements, traditional media.",
            "cinematic": "Use film terminology: camera angles, lighting setups, color grading, cinematic composition.",
            "anime": "Include anime/manga specific terms: art style, character design, Japanese aesthetic elements.",
            "fantasy": "Incorporate fantasy elements: magical lighting, mythical creatures, enchanted environments.",
            "sci-fi": "Add futuristic elements: advanced technology, space themes, cyberpunk aesthetics.",
            "vintage": "Include retro elements: vintage photography, classic art styles, nostalgic atmosphere.",
            "minimalist": "Focus on simplicity: clean lines, minimal elements, negative space, simple compositions.",
            "abstract": "Emphasize abstract concepts: geometric forms, color relationships, non-representational elements.",
            "custom": "Use the provided style guidance."
        }
        
        detail_instructions = {
            "basic": "Provide concise, essential prompt elements.",
            "detailed": "Include comprehensive descriptions with specific details.",
            "very_detailed": "Create highly detailed prompts with extensive descriptive elements.",
            "ultra_detailed": "Generate extremely detailed prompts with technical specifications and nuanced descriptions."
        }
        
        return f"""
{base_instructions[mode]}

STYLE FOCUS: {style_guides.get(style, style_guides['custom'])}

DETAIL LEVEL: {detail_instructions[detail_level]}

GUIDELINES:
1. Create prompts that are specific and actionable for AI image generation
2. Use proper prompt structure with main subject, environment, lighting, style, and technical details
3. Separate positive elements (what to include) from negative elements (what to avoid)
4. Include relevant technical terms and artistic vocabulary
5. Consider composition, color theory, and visual hierarchy
6. Make prompts that will produce high-quality, coherent results

OUTPUT FORMAT:
- Provide a clear, well-structured positive prompt
- Include a separate negative prompt for elements to avoid
- Give a brief analysis of your prompt choices
"""

    def _get_mode_specific_prompt(self, mode, base_prompt, reference_image_desc=""):
        """Generate mode-specific instructions."""
        
        prompts = {
            "create_from_image": f"""
Analyze this image and create an optimized prompt for recreating similar images:

IMAGE ANALYSIS: {reference_image_desc}

Create a detailed prompt that captures:
- Main subject and composition
- Lighting and atmosphere
- Style and artistic approach
- Technical quality indicators
- Environmental details
""",
            
            "refine_prompt": f"""
Original prompt: "{base_prompt}"

Enhance this prompt by:
- Adding specific technical details
- Improving clarity and structure
- Including relevant style keywords
- Optimizing for better AI generation results
- Maintaining the original intent while improving effectiveness
""",
            
            "creative_variations": f"""
Base concept: "{base_prompt}"

Create creative variations by:
- Exploring different artistic interpretations
- Adding unique creative elements
- Suggesting alternative compositions or styles
- Maintaining core concept while adding innovation
- Providing fresh perspectives on the theme
""",
            
            "style_transfer": f"""
Original concept: "{base_prompt}"

Adapt this concept to the specified style by:
- Incorporating style-specific terminology
- Adjusting technical parameters for the style
- Adding appropriate artistic elements
- Maintaining concept coherence in the new style
- Ensuring authentic style representation
"""
        }
        
        return prompts.get(mode, prompts["create_from_image"])

    def generate_prompt(self, glm_model, mode, base_prompt, style, detail_level, creativity, max_tokens, reference_image=None, negative_elements=""):
        model = glm_model["model"]
        processor = glm_model["processor"]
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        import time
        
        comfyui_temp = get_comfyui_temp_dir()
        temp_image_path = None
        
        try:
            # Prepare system prompt
            system_prompt = self._get_system_prompt(mode, style, detail_level)
            
            # Handle reference image if provided
            reference_image_desc = ""
            if reference_image is not None:
                # Convert and save reference image
                img_tensor = reference_image[0]
                img_array = (255.0 * img_tensor.detach().cpu().numpy()).clip(0, 255).astype(np.uint8)
                pil_image = Image.fromarray(img_array)
                
                temp_image_path = os.path.join(comfyui_temp, f"glm46v_prompt_{int(time.time())}_{os.getpid()}.png")
                pil_image.save(temp_image_path, 'PNG')
                
                print(f"Prompt Generator: Processing reference image, size: {pil_image.size}")
                
                # First, analyze the image
                analyze_messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "url": temp_image_path},
                        {"type": "text", "text": "Analyze this image in detail. Describe the subject, composition, lighting, style, colors, mood, and any notable artistic or technical elements."}
                    ],
                }]
                
                analyze_inputs = processor.apply_chat_template(
                    analyze_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt"
                )
                
                if "pixel_values" not in analyze_inputs:
                    return ("Error: Reference image not processed correctly", "", "Error: Image processing failed")
                
                # Move to device
                device = next(model.parameters()).device
                analyze_processed = {}
                for k, v in analyze_inputs.items():
                    if isinstance(v, torch.Tensor):
                        analyze_processed[k] = v.to(device)
                    else:
                        analyze_processed[k] = v
                analyze_processed.pop("token_type_ids", None)
                
                # Generate image analysis
                with torch.no_grad():
                    tokenizer = getattr(processor, "tokenizer", None)
                    pad_token_id = None
                    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
                        pad_token_id = tokenizer.eos_token_id
                    
                    analyze_ids = model.generate(
                        **analyze_processed,
                        max_new_tokens=300,
                        temperature=0.3,
                        do_sample=True,
                        pad_token_id=pad_token_id,
                        use_cache=True,
                    )
                
                # Decode analysis
                input_len = analyze_processed["input_ids"].shape[1]
                seq = analyze_ids[0]
                if seq.shape[0] > input_len:
                    out_tokens = seq[input_len:-1] if seq.shape[0] > (input_len + 1) else seq[input_len:]
                    if tokenizer is not None:
                        reference_image_desc = tokenizer.decode(out_tokens, skip_special_tokens=False)
                    else:
                        reference_image_desc = processor.decode(out_tokens, skip_special_tokens=False)
                
                # Clean up analysis tensors
                del analyze_ids, analyze_processed
                
                print(f"✓ Reference image analyzed successfully")
            
            # Generate mode-specific prompt
            mode_prompt = self._get_mode_specific_prompt(mode, base_prompt, reference_image_desc)
            
            # Add negative elements if provided
            if negative_elements.strip():
                mode_prompt += f"\n\nAVOID THESE ELEMENTS: {negative_elements}"
            
            # Create final messages
            if reference_image is not None and temp_image_path:
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "url": temp_image_path},
                            {"type": "text", "text": mode_prompt}
                        ],
                    }
                ]
            else:
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                    {"role": "user", "content": [{"type": "text", "text": mode_prompt}]}
                ]
            
            # Process final prompt generation
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            if inputs is None:
                return ("Error: Prompt processing failed", "", "Error: Input processing failed")
            
            # Move to device
            device = next(model.parameters()).device
            processed_inputs = {}
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    processed_inputs[k] = v.to(device)
                else:
                    processed_inputs[k] = v
            processed_inputs.pop("token_type_ids", None)
            
            # Generate prompt
            with torch.no_grad():
                tokenizer = getattr(processor, "tokenizer", None)
                pad_token_id = None
                if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
                    pad_token_id = tokenizer.eos_token_id
                
                generated_ids = model.generate(
                    **processed_inputs,
                    max_new_tokens=max_tokens,
                    temperature=creativity,
                    do_sample=creativity > 0,
                    pad_token_id=pad_token_id,
                    use_cache=True,
                )
            
            if generated_ids is None or len(generated_ids) == 0:
                return ("Error: Generation failed", "", "Error: No output generated")
            
            # Decode output
            input_len = processed_inputs["input_ids"].shape[1]
            seq = generated_ids[0]
            
            if seq.shape[0] <= input_len:
                raw_output = ""
            else:
                out_tokens = seq[input_len:-1] if seq.shape[0] > (input_len + 1) else seq[input_len:]
                if out_tokens is None or out_tokens.numel() == 0:
                    raw_output = ""
                else:
                    if tokenizer is not None:
                        raw_output = tokenizer.decode(out_tokens, skip_special_tokens=False)
                    else:
                        raw_output = processor.decode(out_tokens, skip_special_tokens=False)
            
            # Parse output to extract positive prompt, negative prompt, and analysis
            output_text = self._strip_thinking_tags(raw_output)
            
            # Simple parsing - look for common patterns
            positive_prompt = ""
            negative_prompt = ""
            analysis = ""
            
            lines = output_text.split('\n')
            current_section = "positive"
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                # Detect section headers
                if any(keyword in line.lower() for keyword in ['positive prompt', 'main prompt', 'prompt:']):
                    current_section = "positive"
                    continue
                elif any(keyword in line.lower() for keyword in ['negative prompt', 'avoid', 'exclude']):
                    current_section = "negative"
                    continue
                elif any(keyword in line.lower() for keyword in ['analysis', 'explanation', 'reasoning']):
                    current_section = "analysis"
                    continue
                
                # Add content to appropriate section
                if current_section == "positive":
                    if positive_prompt:
                        positive_prompt += " " + line
                    else:
                        positive_prompt = line
                elif current_section == "negative":
                    if negative_prompt:
                        negative_prompt += " " + line
                    else:
                        negative_prompt = line
                elif current_section == "analysis":
                    if analysis:
                        analysis += " " + line
                    else:
                        analysis = line
            
            # Fallback: if no clear sections found, use the whole output as positive prompt
            if not positive_prompt and output_text:
                positive_prompt = output_text
                analysis = f"Generated {mode} prompt with {style} style at {detail_level} detail level."
            
            # Clean up
            del generated_ids, processed_inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            print(f"✓ Prompt generated successfully: {len(positive_prompt)} chars positive, {len(negative_prompt)} chars negative")
            
            return (positive_prompt.strip(), negative_prompt.strip(), analysis.strip())
        
        except torch.cuda.OutOfMemoryError as e:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            error_msg = f"CUDA Out of Memory during prompt generation. Try reducing max_tokens. Error: {str(e)}"
            return (f"Error: {error_msg}", "", f"Error: {error_msg}")
        except Exception as e:
            error_msg = f"Error during prompt generation: {str(e)}"
            return (f"Error: {error_msg}", "", f"Error: {error_msg}")
        finally:
            # Clean up temp files
            if temp_image_path and os.path.exists(temp_image_path):
                try:
                    os.unlink(temp_image_path)
                    print(f"Prompt Generator: Cleaned up temp file")
                except Exception as cleanup_error:
                    print(f"Warning: Failed to cleanup prompt generator temp file: {cleanup_error}")

    def _strip_thinking_tags(self, text):
        """Remove <think>...</think> tags and their content from output."""
        import re
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned.strip())
        return cleaned


# Node mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "NiutonianGLM46VLoader": GLM46VLoader,
    "NiutonianGLM46VDescriber": GLM46VDescriber,
    "NiutonianGLM46VAgenticSampler": GLM46VAgenticSampler,
    "NiutonianGLM46VPromptGenerator": GLM46VPromptGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NiutonianGLM46VLoader": "Niutonian GLM-4.6V Model Loader",
    "NiutonianGLM46VDescriber": "Niutonian GLM-4.6V Image Describer", 
    "NiutonianGLM46VAgenticSampler": "Niutonian GLM-4.6V Agentic Sampler",
    "NiutonianGLM46VPromptGenerator": "Niutonian GLM-4.6V Prompt Generator",
}