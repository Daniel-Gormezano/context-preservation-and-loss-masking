# Third-party sources and terms

## Pretrained model and tokenizer

Source: [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`.

The publisher identifies the model under Apache License 2.0. A copy of the license text is included at [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). The prepared datasets and verification model bundles include the published tokenizer's vocabulary and configuration files. Those files retain their original terms. The archive does not contain the pretrained base-model weights; model loading downloads the pinned revision from the publisher. The included LoRA adapters were produced by the recorded integration runs.

Attribution, architecture, revision, and adaptation details are also recorded in [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and `references.bib`.

## Installed software

PyTorch, Transformers, PEFT, Accelerate, Tokenizers, Safetensors, NumPy, pandas, Matplotlib, python-docx, and ReportLab are installed dependencies. Their implementations are not copied into this repository. Each retains its own license and notices supplied with its distribution. The tested versions are recorded in [results/environment.json](results/environment.json).

## Project-created materials

Original project code is covered by [LICENSE](LICENSE). The generated mathematics dataset and annotations are covered by [DATA_LICENSE.txt](DATA_LICENSE.txt). These grants do not relicense the external model, tokenizer, cited papers, or installed dependencies.

## Research references

The project cites the motivating packing paper, LoRA, the model source, and official implementation documentation in [references.bib](references.bib). It does not redistribute copies of the research papers.

