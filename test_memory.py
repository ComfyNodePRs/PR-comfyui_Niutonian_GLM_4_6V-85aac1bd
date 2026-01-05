#!/usr/bin/env python3
"""
Test script to validate Niutonian GLM-4.6V memory optimizations
"""
import torch
import gc

def print_memory_stats(stage=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"{stage} - CUDA Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
    else:
        print(f"{stage} - CUDA not available")

def test_model_loading():
    """Test model loading with different configurations"""
    print("Testing Niutonian GLM-4.6V model loading with memory optimizations...")
    
    print_memory_stats("Initial")
    
    try:
        from glm_nodes import GLM46VLoader
        
        # Test 1: Load with 4-bit quantization
        print("\n=== Test 1: 4-bit quantization ===")
        loader = GLM46VLoader()
        
        try:
            model_data = loader.load_model(
                device="auto",
                torch_dtype="bfloat16", 
                low_cpu_mem_usage=True,
                load_in_8bit=False,
                load_in_4bit=True
            )
            print("✓ 4-bit quantization successful")
            print_memory_stats("After 4-bit loading")
            
            # Clean up
            del model_data
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ 4-bit quantization failed: {e}")
        
        # Test 2: Load with 8-bit quantization
        print("\n=== Test 2: 8-bit quantization ===")
        try:
            model_data = loader.load_model(
                device="auto",
                torch_dtype="bfloat16",
                low_cpu_mem_usage=True, 
                load_in_8bit=True,
                load_in_4bit=False
            )
            print("✓ 8-bit quantization successful")
            print_memory_stats("After 8-bit loading")
            
            # Clean up
            del model_data
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ 8-bit quantization failed: {e}")
            
        # Test 3: Load with bfloat16 (no quantization)
        print("\n=== Test 3: bfloat16 (no quantization) ===")
        try:
            model_data = loader.load_model(
                device="auto",
                torch_dtype="bfloat16",
                low_cpu_mem_usage=True,
                load_in_8bit=False,
                load_in_4bit=False
            )
            print("✓ bfloat16 loading successful")
            print_memory_stats("After bfloat16 loading")
            
            # Clean up
            del model_data
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ bfloat16 loading failed: {e}")
            
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure transformers and other dependencies are installed")
    
    print_memory_stats("Final")

if __name__ == "__main__":
    test_model_loading()