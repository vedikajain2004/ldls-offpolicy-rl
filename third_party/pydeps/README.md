# Vendored pure-Python dependencies

Param Rudra cannot reach PyPI. The course's shared Bhaskera environment
(`/scratch/ldls-iiitd/ldls2026/master/Bhaskera/.venv-bhaskera`: Python 3.11, torch 2.5.1+cu124,
transformers 5.12.1, Bhaskera 3e2af08) lacks two pure-Python libraries that Bhaskera's LoRA path needs.
They are unpacked here from their PyPI wheels (Apache-2.0) and put first on `PYTHONPATH` by `rudra/env.sh`,
so our versions are used even if someone later installs others into the shared environment:

| package | version | why this version |
|---|---|---|
| peft | 0.22.0 | supports transformers 5.x; needs torch >= 1.13 |
| accelerate | 1.15.0 | newest release that still supports torch 2.5 (1.16 needs torch >= 2.6) |
