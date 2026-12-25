from __future__ import annotations

import os
import subprocess
from typing import Any

from . import ProviderInfo

MODAL_GPU_TIERS: dict[str, dict[str, Any]] = {
    "CPU": {"vram": 64, "cost_per_hour": 0.10, "rank": 0},
    "T4": {"vram": 16, "cost_per_hour": 0.59, "rank": 1},
    "L4": {"vram": 24, "cost_per_hour": 0.80, "rank": 2},
    "A10G": {"vram": 24, "cost_per_hour": 0.99, "rank": 3},
    "A100": {"vram": 40, "cost_per_hour": 2.19, "rank": 4},
    "A100-80GB": {"vram": 80, "cost_per_hour": 2.69, "rank": 5},
    "H100": {"vram": 80, "cost_per_hour": 3.95, "rank": 6},
}

MODAL_INFO = ProviderInfo(
    name="modal",
    display_name="Modal",
    focus="Serverless APIs, jobs & deploy (scale-to-zero, Volumes)",
    free_tier="Starter ($0/mo) with $30/mo free credits",
    paid_plans="Pay-per-second (GPU + CPU + RAM only while running)",
    idle_behavior="Auto scale-to-zero (no charge when idle)",
    gpus="T4 ($0.59/h), L4 ($0.80/h), A10G ($0.99/h), A100 ($2.19-$2.69/h), H100 (~$3.95-$4.29/h), H200, B200",
    credit_expiry="Free credits renew monthly",
    supports_deploy=True,
    supports_extend=True,
    supports_persistent_volumes=True,
    gpu_tiers=MODAL_GPU_TIERS,
    cost_unit="usd",
    login_cmd=("modal", "token", "new"),  # SDK browser login
    pip_package="modal",
)


class ModalProvider:
    info: ProviderInfo = MODAL_INFO

    def check_available(self) -> bool:
        if not self.info.find_cli():
            print("  Modal CLI not found.")
            print(f"  Install: {self.info.install_hint}  (or run `modserve` TUI and press c to connect)")
            return False
        return True

    def ensure_auth(self) -> bool:
        if not self.check_available():
            return False
        token_json = os.path.expanduser("~/.modal/token.json")
        token_toml = os.path.expanduser("~/.modal.toml")
        if (
            not os.path.exists(token_json)
            and not os.path.exists(token_toml)
            and not os.environ.get("MODAL_TOKEN_ID")
        ):
            print("  Modal not authenticated.")
            print("  Run:  modserve auth --provider modal")
            print("  Or:   export MODAL_TOKEN_ID=...")
            print("        export MODAL_TOKEN_SECRET=...")
            return False
        return True

    def auth(self) -> None:
        subprocess.run(["modal", "setup"])

    def ps(self) -> None:
        from src import cli

        cli.cmd_ps_modal()

    def cancel(self, sid: str) -> None:
        from src import cli

        cli.cancel_modal_session(sid)

    def open(self, sid: str) -> None:
        from src import cli

        cli.open_modal_session(sid)

    def usage(self) -> None:
        print("  Modal billing & credits dashboard:")
        print("    https://modal.com/settings/usage")
        print()
        print("  Starter plan includes $30/mo in free credits (renew monthly).")
        print("  Usage is billed pay-per-second with auto scale-to-zero.")
