#!/bin/bash
# Step 4: Convert to GGUF format for use with llama.cpp
# This is optional but allows you to run the model with llama-cli

set -e

echo "=============================================="
echo "GGUF Conversion Script"
echo "=============================================="

# Check if merged model exists
if [ ! -d "tiny_llama_merged" ]; then
    echo "Error: Merged model not found!"
    echo "Please run step2_merge.py first!"
    exit 1
fi

# Clone llama.cpp if not exists
if [ ! -d "llama.cpp" ]; then
    echo "Cloning llama.cpp..."
    git clone https://github.com/ggerganov/llama.cpp
fi

cd llama.cpp

# Install Python requirements for conversion
echo "Installing conversion requirements..."
pip install -r requirements.txt 2>/dev/null || pip install gguf

# Build llama.cpp
echo "Building llama.cpp..."
mkdir -p build
cd build
cmake .. -DLLAMA_CURL=OFF
make -j$(nproc)
cd ..

# Convert model to GGUF
echo "Converting model to GGUF format..."
python convert_hf_to_gguf.py ../tiny_llama_merged --outtype f16 --outfile ../trained_llama.gguf

cd ..

echo ""
echo "=============================================="
echo "Conversion complete!"
echo "=============================================="
echo ""
echo "GGUF file created: trained_llama.gguf"
echo ""
echo "To test with llama-cli:"
echo "  ./llama.cpp/build/bin/llama-cli -m trained_llama.gguf -p \"Question: What is Laravel?\nAnswer:\""
echo ""
echo "For interactive chat:"
echo "  ./llama.cpp/build/bin/llama-cli -m trained_llama.gguf -i"
