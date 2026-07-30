# Experiment tracker

| Stage | Command | Status | Artifact |
|---|---|---:|---|
| Unit tests | `pytest` | passed (26) | Python 3.12 clean environment |
| Static checks | `ruff check src tests` | passed | Python 3.12 clean environment |
| MJCF smoke | `dexvla smoke --steps 12` | passed | 22 action / 31 state / 5 sensors / 2 cameras |
| Native collection | `dexvla collect --episodes 1 --max-steps 8` | passed | temporary smoke dataset |
| Dataset validation | `dexvla validate <path>` | passed | 1 episode / 8 aligned frames |
| Wheel build/assets | `pip wheel --no-deps .` + `unzip -l` | passed | 10.5 MB wheel; MJCF/STL/licenses present |
| Claude Code audit | local CLI 2.1.220 | passed + remediated | `docs/AUDIT_RESOLUTION.md` |
| LeRobot export | Ubuntu training host | pending external gate | LeRobot v3 dataset |
| SmolVLA fine-tune | Ubuntu CUDA host | pending | checkpoint |
| Multi-seed evaluation | Ubuntu CUDA host | pending | JSON/CSV metrics |
