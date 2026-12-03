"""Thin hellaswag entry point; install the shared src package before use."""

if __name__ == '__main__':
    from compcrc.runtime.cli import run_dataset
    raise SystemExit(run_dataset('hellaswag'))
