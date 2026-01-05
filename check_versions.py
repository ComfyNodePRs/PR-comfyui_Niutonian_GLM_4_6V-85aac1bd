#!/usr/bin/env python3
"""
Simple script to check versions of required packages for Niutonian GLM-4.6V
"""

def check_versions():
    print("=== Niutonian GLM-4.6V Package Version Check ===")
    
    packages = [
        'transformers',
        'torch', 
        'bitsandbytes',
        'accelerate',
        'huggingface_hub'
    ]
    
    for package in packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'Unknown')
            print(f"{package}: {version}")
        except ImportError:
            print(f"{package}: NOT INSTALLED")
    
    print("\n=== Requirements for Niutonian GLM-4.6V ===")
    print("transformers: >=5.0.0rc0 (CRITICAL - needs prerelease)")
    print("bitsandbytes: >=0.46.1 (for quantization)")
    print("torch: >=2.0.0")
    print("accelerate: any recent version")
    
    # Check if transformers is compatible
    try:
        import transformers
        version = transformers.__version__
        if version.startswith('5.'):
            print(f"\n✓ Transformers {version} should work with Niutonian GLM-4.6V")
        else:
            print(f"\n✗ Transformers {version} is too old for Niutonian GLM-4.6V")
            print("Run: pip install --upgrade --pre transformers")
    except ImportError:
        print("\n✗ Transformers not installed")

if __name__ == "__main__":
    check_versions()