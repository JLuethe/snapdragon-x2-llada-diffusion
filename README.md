# LLaDA-8B-Instruct on Snapdragon X2

Local masked diffusion inference on the ASUS Zenbook A16 with 48 GB of shared memory and ARM64 Linux. This project uses [diffuse-cpp](https://github.com/iafiscal1212/diffuse-cpp) for the CPU graph and the [official tokenizer](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) for a single chat turn.

## CPU quick start

Install Git, CMake, a C++17 compiler with OpenMP, curl and uv. Allow about 8 GB of disk space. The setup downloads a [5.47 GB Q4_K_M GGUF](https://huggingface.co/diffuse-cpp/LLaDA-8B-Instruct-GGUF) and checks its SHA-256.

```bash
./setup.sh
./run-llada "What is the capital of France?" -n 16 -s 16
```

Use `--json` for the full generated IDs and elapsed time. A diffusion step fills one or more slots. Output after the first end marker is excluded from the displayed answer but remains in the raw IDs.

Original scripts are MIT licensed. External software, weights and tokenizer files retain their respective terms.
