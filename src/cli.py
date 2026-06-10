import argparse
import collections
import json
import math
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

MODAL_ROOT = pathlib.Path(__file__).resolve().parent.parent / "app.py"
APP_NAME = "modserve"

GPU_TIERS = {
    "T4":         {"vram": 16, "cost_per_hour": 0.50, "rank": 1},
    "L4":         {"vram": 24, "cost_per_hour": 0.80, "rank": 2},
    "A10G":       {"vram": 24, "cost_per_hour": 1.20, "rank": 3},
    "A100":       {"vram": 40, "cost_per_hour": 2.50, "rank": 4},
    "A100-80GB":  {"vram": 80, "cost_per_hour": 3.00, "rank": 5},
    "H100":       {"vram": 80, "cost_per_hour": 4.00, "rank": 6},
}

GPU_CLASS_MAP = {
    "T4": "t4",
    "L4": "l4",
    "A10G": "a10g",
    "A100": "a100",
    "A100-80GB": "a100_80gb",
    "H100": "h100",
}


def parse_duration(s: str) -> int:
    s = s.strip().lower()
    if s.endswith("d"):
        return int(s[:-1]) * 86400
    if s.endswith("h"):
        return int(s[:-1]) * 3600
    if s.endswith("m"):
        return int(s[:-1]) * 60
    if s.endswith("s"):
        return int(s[:-1])
    return int(s)


def fmt(secs: int) -> str:
    h, r = divmod(secs, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def check_modal() -> bool:
    if not shutil.which("modal"):
        print("  Modal CLI not found.")
        print("  Install: pip install modal")
        return False
    return True


def ensure_auth() -> bool:
    if not check_modal():
        return False
    token_json = os.path.expanduser("~/.modal/token.json")
    token_toml = os.path.expanduser("~/.modal.toml")
    if not os.path.exists(token_json) and not os.path.exists(token_toml) and not os.environ.get("MODAL_TOKEN_ID"):
        print("  Modal not authenticated.")
        print("  Run:  modserve auth")
        print("  Or:   export MODAL_TOKEN_ID=...")
        print("        export MODAL_TOKEN_SECRET=...")
        return False
    return True


def get_sessions():
    import modal
    return modal.Dict.from_name("llm-sessions", create_if_missing=True)


def get_workspace() -> str:
    try:
        import modal
        return modal.config._profile.active_workspace or "ws"
    except Exception:
        return "ws"


def gpu_url_name(gpu: str, engine: str = "vllm") -> str:
    gpu_part = GPU_CLASS_MAP.get(gpu, gpu.lower().replace("-", "_"))
    return f"{gpu_part}_{engine}"


def make_url(ws: str, gpu: str, sid: str, suffix: str = "", engine: str = "vllm") -> str:
    gpu_cls = gpu_url_name(gpu, engine)
    app_name = f"llm-{suffix}" if suffix else "llm"
    return f"https://{ws}--{app_name}-{gpu_cls}-v1.modal.run?s={sid}"


def estimate_model_params(model_id: str, hf_token: str = "") -> dict:
    from huggingface_hub import hf_hub_download

    try:
        config_path = hf_hub_download(model_id, "config.json", token=hf_token or None, force_download=True)
        with open(config_path) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return {"params_b": None, "error": str(e)}

    hidden = config.get("hidden_size") or config.get("d_model") or 0
    layers = (
        config.get("num_hidden_layers")
        or config.get("num_layers")
        or config.get("n_layer")
        or 0
    )
    vocab = config.get("vocab_size") or 0
    heads = config.get("num_attention_heads") or 0
    kv_heads = config.get("num_key_value_heads") or heads
    head_dim = config.get("head_dim") or (hidden // heads if heads else 0)
    inter = config.get("intermediate_size") or hidden * 4

    if not hidden or not layers or not vocab:
        return {"params_b": None, "error": "Cannot estimate size"}

    embed = hidden * vocab
    attn = layers * 4 * hidden * (head_dim * 2 * kv_heads if kv_heads else hidden)
    mlp = layers * 3 * hidden * inter
    params = (embed + attn + mlp) / 1e9

    return {
        "params_b": round(params, 1),
        "model_type": config.get("model_type", "unknown"),
    }


def recommend_gpu(params_b: float) -> str:
    if params_b is None:
        return "T4"
    req = params_b * 2.5
    sorted_gpus = sorted(GPU_TIERS.items(), key=lambda x: x[1]["rank"])
    for name, info in sorted_gpus:
        if req <= info["vram"] * 0.85:
            return name
    return "H100"


def check_gpu_fit(params_b: float, gpu: str) -> tuple[bool, str, str]:
    if params_b is None:
        return True, "", ""
    gpu_info = GPU_TIERS.get(gpu)
    if not gpu_info:
        return True, "", ""
    req = params_b * 2.5
    avail = gpu_info["vram"] * 0.85
    if req <= avail:
        return True, "", ""
    recommended = recommend_gpu(params_b)
    rec_info = GPU_TIERS.get(recommended, gpu_info)
    msg = f"  Model ~{params_b}B params needs ~{math.ceil(req)} GB VRAM.\n  {gpu} has only {gpu_info['vram']} GB."
    suggestion = f"  Suggested: --gpu {recommended} ({rec_info['vram']} GB, ${rec_info['cost_per_hour']:.2f}/h)"
    return False, msg, suggestion


def get_idle_seconds() -> float:
    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["/usr/sbin/ioreg", "-c", "IOHIDSystem"],
                capture_output=True, text=True, timeout=2,
            )
            for line in r.stdout.split("\n"):
                if "HIDIdleTime" in line:
                    m = re.search(r"(\d+)", line)
                    if m:
                        return int(m.group(1)) / 1_000_000_000
        except Exception:
            pass
    return 0.0


def live_dashboard(sid, timeout_secs, proc, url, model_name, gpu_tier, ignore_sleep=False):
    start = time.time()
    killed = [False]
    output_buffer: collections.deque[str] = collections.deque(maxlen=5000)
    gpu_cache = "?"
    throughput = "?"
    download_pct = "?"
    hourly = GPU_TIERS.get(gpu_tier, {}).get("cost_per_hour", 0)
    last_render = time.time()
    last_idle_check = 0.0
    idle_warned = False

    def reader():
        for line in proc.stdout:
            output_buffer.append(line)
        proc.stdout.close()

    def die(reason=""):
        print()
        print(f"  {reason}")
        if not killed[0]:
            killed[0] = True
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(0)

    def handle_sigint(sig, frame):
        die("Shutting down session by user...")

    signal.signal(signal.SIGINT, handle_sigint)
    t = threading.Thread(target=reader, daemon=True)
    t.start()

    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
    from rich.table import Table

    main_progress = Progress(
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        BarColumn(),
        TimeElapsedColumn(),
    )
    main_task = main_progress.add_task("", total=timeout_secs)

    gpu_progress = Progress(
        TextColumn("[bold]GPU Cache[/]"),
        BarColumn(),
        TextColumn("{task.percentage:.1f}%"),
    )
    gpu_task = gpu_progress.add_task("", total=100)
    last_parse = 0.0
    last_remote_sync = 0.0
    import modal as _modal

    with Live(refresh_per_second=4, screen=True) as live:
        while proc.poll() is None:
            now = time.time()
            elapsed = now - start
            # ── Remote sync: pull remaining time from container ──
            if now - last_remote_sync > 30:
                last_remote_sync = now
                try:
                    _d = _modal.Dict.from_name("llm-sessions", create_if_missing=True)
                    _c = _d.get(sid, {})
                    _r = _c.get("remaining_seconds")
                    if _r is not None:
                        remaining = _r
                        elapsed = timeout_secs - remaining
                except (OSError, _modal.exception.ApiError):
                    pass
            remaining = max(0, timeout_secs - elapsed)

            main_progress.update(main_task, completed=elapsed)

            # ── Sleep detection (pause/resume) ────────────
            if not ignore_sleep and last_render > 0:
                gap = now - last_render
                if gap > 5:
                    paused_since = time.time()
                    print(f"\n  ⏸ System suspended ({gap:.0f}s). Paused (Ctrl+C to stop)...")
                    while proc.poll() is None:
                        check = time.time()
                        time.sleep(1)
                        if time.time() - check <= 2:
                            break
                    else:
                        die("Session ended during suspend.")
                    suspended = time.time() - paused_since
                    print(f"  ▶ Resumed after {suspended:.0f}s.")
                    last_render = time.time()
                    continue
            last_render = now

            # ── Idle detection (every 30s) ─────────────────
            if not ignore_sleep and now - last_idle_check > 30:
                last_idle_check = now
                idle = get_idle_seconds()
                if idle < 60:
                    idle_warned = 0.0
                elif idle > 600 and idle_warned == 0.0:
                    idle_warned = time.time()
                elif idle > 600 and idle_warned > 0 and time.time() - idle_warned > 120:
                    die(f"System idle for {int(idle)}s. Cancelling session...")

            # ── Parse vLLM logs ────────────────────────────
            if now - last_parse >= 5:
                last_parse = now
                for line in reversed(list(output_buffer)[-200:]):
                    m = re.search(r"GPU\s*KV\s*cache\s*usage:\s*([\d.]+)%", line)
                    if m:
                        gpu_cache = m.group(1)
                    m2 = re.search(r"Avg\s*(?:request|prompt)\s*throughput:\s*([\d.]+)\s*tok/s", line)
                    if m2:
                        throughput = m2.group(1)
                    m3 = re.search(r"^\s*(\d+)%\|", line)
                    if m3 and download_pct == "?":
                        download_pct = m3.group(1)
                if gpu_cache != "?":
                    gpu_progress.update(gpu_task, completed=float(gpu_cache))

            current_cost = hourly * (elapsed / 3600)

            table = Table.grid(padding=(0, 2))
            table.add_column()
            table.add_column()

            table.add_row("Model", f"[bold]{model_name}[/]")
            table.add_row("GPU", f"{gpu_tier}  [dim]${hourly:.2f}/h[/]")
            table.add_row("Status", "[bold green]Running[/]" if remaining > 0 else "[red]Expired[/]")
            table.add_row("Remaining", f"[bold]{fmt(int(remaining))}[/]" if remaining > 0 else "[red]0:00:00[/]")
            table.add_row("Elapsed", f"[dim]{fmt(int(elapsed))}[/]")
            if not ignore_sleep:
                table.add_row("Sleep", "[dim]pause on sleep[/]")
            if download_pct != "?":
                table.add_row("Download", f"{download_pct}%")
            if throughput != "?":
                table.add_row("Throughput", f"{throughput} tok/s")
            table.add_row("Cost", f"${current_cost:.2f}  [dim]running[/]")
            table.add_row("URL", url)

            grid = Table.grid()
            grid.add_row(Panel(table, title=f"[bold]{APP_NAME}[/]", border_style="blue"))
            grid.add_row(Panel(main_progress, border_style="dim"))
            if gpu_cache != "?":
                grid.add_row(Panel(gpu_progress, border_style="dim"))
            grid.add_row(Panel(
                f"[dim]Ctrl+C to stop | curl {url}/v1/chat/completions -d {{\"model\":\"{model_name}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}[/]",
                border_style="dim",
            ))
            live.update(grid)
            time.sleep(0.25)

        return killed[0]


def cmd_auth(args):
    subprocess.run(["modal", "setup"])


def cmd_deploy(args):
    if not ensure_auth():
        sys.exit(1)
    label = f" (suffix: {args.suffix})" if args.suffix else ""
    print(f"  Deploying app.py{label}...")
    path = str(MODAL_ROOT)
    env = os.environ.copy()
    if args.suffix:
        env["MODERVE_SUFFIX"] = args.suffix
    subprocess.run(["modal", "deploy", path], env=env)


def cmd_run(args):
    if not ensure_auth():
        sys.exit(1)

    engine_name = args.engine
    model_name = args.model or ""
    gguf_model = args.gguf_model or ""
    gguf_filename = ""

    if engine_name == "vllm":
        if not model_name:
            print("  --model is required with --engine vllm")
            sys.exit(1)
    elif engine_name == "llamacpp":
        if not gguf_model:
            print("  --gguf-model is required with --engine llamacpp")
            sys.exit(1)
        if ":" in gguf_model:
            gguf_model, gguf_filename = gguf_model.split(":", 1)
        model_name = model_name or gguf_model

    gpu_tier = args.gpu.upper() if args.gpu else ""
    if gpu_tier and gpu_tier not in GPU_TIERS:
        print(f"  Unknown GPU: {gpu_tier}")
        print(f"  Options: {', '.join(GPU_TIERS.keys())}")
        sys.exit(1)

    args.ignore_sleep = args.ignore_sleep or args.keep_alive
    sid = args.session or "current"
    timeout_secs = parse_duration(args.timeout)
    hf_token = args.hf_token or ""
    api_key = args.api_key or ""

    print(f"  Checking model size...")
    info = estimate_model_params(model_name, hf_token)
    if info["params_b"] is not None:
        print(f"  Params: ~{info['params_b']}B ({info['model_type']})")

    if not gpu_tier:
        if info["params_b"] is not None:
            gpu_tier = recommend_gpu(info["params_b"])
        else:
            gpu_tier = "T4"
    else:
        if info["params_b"] is not None:
            ok, msg, suggestion = check_gpu_fit(info["params_b"], gpu_tier)
            if not ok and not args.force:
                print()
                print(msg)
                print(suggestion)
                print()
                print("  To bypass: add --force")
                sys.exit(1)

    gpu_info = GPU_TIERS.get(gpu_tier, {})
    total_cost = gpu_info.get("cost_per_hour", 0) * (timeout_secs / 3600)

    print(f"  GPU:      {gpu_tier} ({gpu_info.get('vram', '?')} GB)")
    print(f"  Duration: {args.timeout} (${total_cost:.2f} max)")
    print()

    if not args.yes:
        try:
            resp = input("  Confirm? [Y/n]: ").strip().lower()
            if resp and resp != "y":
                print("  Cancelled.")
                sys.exit(0)
        except EOFError:
            pass

    sessions = get_sessions()
    sessions[sid] = {
        "model_id": model_name,
        "hf_token": hf_token,
        "api_key": api_key,
        "timeout": timeout_secs,
        "gpu": gpu_tier,
        "suffix": args.suffix or "",
        "engine": engine_name,
        "gguf_model": gguf_model,
        "gguf_filename": gguf_filename,
    }

    ws = get_workspace()
    gpu_cls = gpu_url_name(gpu_tier, engine_name)
    url = make_url(ws, gpu_tier, sid, args.suffix, engine_name)

    if args.keep_alive:
        print()
        print(f"  Engine: {engine_name}")
        print("  Session started (keep-alive)")
        print(f"  URL:  {url}")
        print(f"  GPU:  {gpu_tier} (${gpu_info.get('cost_per_hour', 0):.2f}/h)")
        print(f"  Cost: ${total_cost:.2f} max ({args.timeout})")
        print()
        print(f"  curl {url}/v1/chat/completions \\")
        print(f"    -H 'Content-Type: application/json' \\")
        if api_key:
            print(f"    -H 'Authorization: Bearer {api_key}' \\")
        print(f"    -d '{{\"model\":\"{model_name}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}'")
        print()
        print("  Need to deploy first:")
        print("    modserve deploy")
        return

    modal_file = str(MODAL_ROOT)
    cmd = ["modal", "serve", modal_file]

    env = os.environ.copy()
    if args.suffix:
        env["MODERVE_SUFFIX"] = args.suffix
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    serve_url = make_url(ws, gpu_tier, sid, args.suffix, engine_name).replace(".modal.run", "-dev.modal.run")
    dash_url = None
    for line in proc.stdout:
        print(line, end="", file=sys.stderr)
        if not dash_url and (m := re.search(r"https://modal\.com/apps/\S+", line)):
            dash_url = m.group(0)

    user_cancelled = live_dashboard(
        sid, timeout_secs, proc, serve_url, model_name, gpu_tier, ignore_sleep=args.ignore_sleep
    )

    try:
        if not user_cancelled:
            del sessions[sid]
    except KeyError:
        pass


def cmd_ps(args):
    if not ensure_auth():
        sys.exit(1)

    sessions = get_sessions()
    keys = list(sessions.keys())

    if not keys:
        print("  No active sessions.")
        return

    for k in keys:
        c = sessions.get(k, {})
        model = c.get("model_id", "?")
        gpu = c.get("gpu", "?")
        timeout = c.get("timeout", "?")
        suffix = c.get("suffix", "")
        engine = c.get("engine", "vllm")
        ws = get_workspace()
        url = make_url(ws, gpu, k, suffix, engine)
        tag = f"[{suffix}]" if suffix else ""
        print(f"  {str(k):20s}  {str(model):40s}  {str(gpu):6s}  {str(engine):8s}  {str(timeout)+'s':8s}  {url}  {tag}")


def cmd_cancel(args):
    if not ensure_auth():
        sys.exit(1)

    sid = args.session or "current"
    sessions = get_sessions()
    try:
        del sessions[sid]
        print(f"  Session '{sid}' cancelled.")
    except KeyError:
        print(f"  Session '{sid}' not found.")


def cmd_open(args):
    if not ensure_auth():
        sys.exit(1)

    import webbrowser
    sid = args.session or "current"
    sessions = get_sessions()
    c = sessions.get(sid, {})
    gpu = c.get("gpu", "T4")
    suffix = c.get("suffix", "")
    engine = c.get("engine", "vllm")
    ws = get_workspace()
    url = make_url(ws, gpu, sid, suffix, engine)
    webbrowser.open(url)
    print(f"  Opened: {url}")


def main():
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="Deploy any Hugging Face model as a private OpenAI-compatible API on Modal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s run --model mistralai/Mistral-7B-Instruct-v0.3 --timeout 2h
  %(prog)s run --model meta-llama/Llama-3.2-3B-Instruct --timeout 30m --gpu L4
  %(prog)s run --engine llamacpp --gguf-model Qwen/Qwen2.5-7B-Instruct-GGUF --timeout 2h
  %(prog)s run --engine llamacpp --gguf-model w-ahmad/Qwopus3.5-9B-Coder-MTP-GGUF-MoQ:MoQ-Quants/MoQ-4.4.gguf --timeout 2h
  %(prog)s run --model mistralai/Mistral-7B-Instruct-v0.3 --timeout 2h --keep-alive

First time? Run:  %(prog)s auth
""",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("auth", help="Authenticate with Modal (opens browser)").set_defaults(func=cmd_auth)

    deploy_parser = sub.add_parser("deploy", help="Deploy the Modal app (required for --keep-alive)")
    deploy_parser.add_argument("--suffix", default="", help="Deployment suffix (changes base URL)")
    deploy_parser.set_defaults(func=cmd_deploy)

    run_parser = sub.add_parser("run", help="Start an inference session")
    run_parser.add_argument("--model", default="", help="Hugging Face model ID (required with --engine vllm)")
    run_parser.add_argument("--timeout", default="1h", help="Duration: 30m, 1h, 2h, 1d (default: 1h)")
    run_parser.add_argument("--gpu", default="", help="GPU tier (default: auto): T4, L4, A10G, A100, A100-80GB, H100")
    run_parser.add_argument("--hf-token", default="", help="Hugging Face token (for gated models)")
    run_parser.add_argument("--api-key", default="", help="Protect endpoint with Bearer auth")
    run_parser.add_argument("--session", default="", help="Session name for multiple concurrent models")
    run_parser.add_argument("--suffix", default="", help="Deployment suffix (changes base URL)")
    run_parser.add_argument("--engine", choices=["vllm", "llamacpp"], default="vllm",
                            help="Inference engine (default: vllm)")
    run_parser.add_argument("--gguf-model", default="",
                            help="GGUF model repo (or repo:filename) — required with --engine llamacpp")
    run_parser.add_argument("--keep-alive", action="store_true", help="Keep server running after CLI exits")
    run_parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    run_parser.add_argument("--force", action="store_true", help="Skip GPU fit check")
    run_parser.add_argument("--ignore-sleep", action="store_true", help="Ignore system sleep/idle — keep session alive")
    run_parser.set_defaults(func=cmd_run)

    sub.add_parser("ps", help="List active sessions").set_defaults(func=cmd_ps)

    cancel_parser = sub.add_parser("cancel", help="Cancel a running session")
    cancel_parser.add_argument("--session", default="current", help="Session name (default: current)")
    cancel_parser.set_defaults(func=cmd_cancel)

    open_parser = sub.add_parser("open", help="Open session URL in browser")
    open_parser.add_argument("--session", default="current", help="Session name (default: current)")
    open_parser.set_defaults(func=cmd_open)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
