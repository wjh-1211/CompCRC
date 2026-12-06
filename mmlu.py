"""Thin mmlu entry point; install the shared src package before use."""

DEFAULT_CONFIG = 'config/compcrc/mmlu_research.json'

if __name__ == '__main__':
    from compcrc.runtime.cli import run_dataset
    raise SystemExit(run_dataset('mmlu', default_config=DEFAULT_CONFIG))
