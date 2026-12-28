"""Checks that fail a run in seconds, before anything is allocated (shared by every provider).

Fail-open: when the Hub or a CLI cannot be asked, the run goes ahead.
"""
from __future__ import annotations

import re
import subprocess


def model_problems(model: str, gguf_filename: str = "", drafter: str = "", token: str = "") -> list[str]:
    """What would stop the download on the paid machine: no access to the repo, or a file that is not there."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    wanted: dict[str, list[str]] = {}
    for repo, filename in ((model, gguf_filename), tuple(drafter.rsplit(":", 1)) if ":" in drafter else (drafter, "")):
        repo = repo.split(":", 1)[0]
        if not repo or repo.startswith(("/", ".", "~")) or "://" in repo:
            continue
        wanted.setdefault(repo, [])
        if filename.lower().endswith(".gguf"):
            wanted[repo].append(filename)

    api = HfApi(token=token or None)
    problems = []
    for repo, files in wanted.items():
        try:
            api.auth_check(repo)
            have = set(api.list_repo_files(repo)) if files else set()
        except GatedRepoError:  # subclass of RepositoryNotFoundError: keep it first
            problems.append(f"{repo} is gated: accept its terms on huggingface.co and pass a token (HF_TOKEN).")
            continue
        except RepositoryNotFoundError:
            problems.append(f"{repo} was not found (or is private and the token has no access).")
            continue
        except Exception:
            continue
        problems += [f"{repo} has no file named {name}." for name in files if name not in have]
    return problems


_COLAB_BALANCE_RE = re.compile(r"balance:\s*([\d.,]+)", re.IGNORECASE)


def parse_colab_balance(output: str) -> float | None:
    """Compute units left parsed from `colab usage` output (None when not found)."""
    match = _COLAB_BALANCE_RE.search(output)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def colab_balance() -> float | None:
    """Compute units left according to `colab usage` (None when it cannot be read)."""
    from src.providers import PROVIDERS

    cli = PROVIDERS["colab"].info.find_cli()
    if not cli:
        return None
    try:
        done = subprocess.run([cli, "usage"], capture_output=True, text=True, timeout=30, check=False)
        return parse_colab_balance((done.stdout or "") + (done.stderr or ""))
    except (OSError, subprocess.SubprocessError):
        return None
