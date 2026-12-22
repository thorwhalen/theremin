# About this build

This documentation was built on **2026-12-22 04:51 UTC** from commit f8335e7 on branch main, for **theremin 0.0.8** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.8) is behind the latest release on PyPI (0.0.9): `pip install theremin` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | f8335e7557b295df65ad1bd48f41eb85fe1e764b |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/theremin   |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/theremin                                                           |
| Run          | 50975260120                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | f8335e7557b295df65ad1bd48f41eb85fe1e764b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #0e6a27                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.0.9, newer than the documented version (0.0.8).

## Reproduce

```bash
git clone https://github.com/thorwhalen/theremin && cd theremin
git checkout f8335e7557b295df65ad1bd48f41eb85fe1e764b
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
