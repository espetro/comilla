# HF Jobs operations

Paid overflow venue. Kaggle batch is the free reference; Colab is the supervised second. Scripts in this directory prepare and price jobs. They do not submit.

## Rules of engagement

- Every job has an explicit timeout.
- Every training job writes checkpoints and metrics to remote storage, never only to the ephemeral job disk.
- No long run starts before a 100-step pilot has measured steps/s, VRAM, crop throughput and expected cost.
- Launching a paid job requires explicit user confirmation. `submit.py` prints the `hf jobs run` command and a cost ceiling. `--submit` is refused on purpose.
- Credentials stay in the repo-root `.env` or the job secret mount. Never print them, never commit them.

## Layout

- `submit.py` prints the priced command for the measured VSR pilot (`python -m training.pilot --steps 100 --kill-resume-drill`). Artifact dir: `/run/artifacts/pilot` on volume `espetro/comilla-artifacts`.
- Future `train/` job definitions, one per experiment, named by date and hypothesis. Not in this change: the auto_avsr recipe waits on M3.1/M3.2 accepted data.

## Local dry run

```bash
python ops/hf_jobs/submit.py
python ops/hf_jobs/submit.py --tier t4-small --timeout-minutes 30
```

See `ops/training-pilot.md` for the pilot contract and `docs/autonomy-policy.md` for the compute caps.
