"""Install ElectroCat with local search, personal import and on-demand updates.

Run from anywhere:
  python <path-to-electrocat_kb>/install.py [--client codex|antigravity|all] [--update]
Steps: preflight -> dependencies (core + fastembed offline ONNX) ->
       CLI smoke & real stdio MCP check -> client MCP registration & skill setup.
By default, existing registrations pointing to another path are warned & kept;
pass --update to replace an older registration with this package's path.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

PACKAGE = Path(__file__).resolve().parent
PARENT = PACKAGE.parent
SKILL_SRC = PACKAGE / "skill"
CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
SKILL_DST = CODEX_HOME / "skills" / "electrocat"
CONFIG = CODEX_HOME / "config.toml"
ANTIGRAVITY_CONFIG_DIR = Path(os.environ.get("ANTIGRAVITY_CONFIG_DIR", Path.home() / ".gemini" / "config"))
AGY_MCP_CONFIG = ANTIGRAVITY_CONFIG_DIR / "mcp_config.json"
AGY_SKILL_DST = ANTIGRAVITY_CONFIG_DIR / "skills" / "electrocat"

TSINGHUA_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"
CORE_DEPS = ["numpy>=1.24", "PyMuPDF>=1.24", "python-docx>=1.1", "requests>=2.31", "PyYAML>=6.0"]


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def _pip_install(packages: list[str]) -> subprocess.CompletedProcess:
    res = run([sys.executable, "-m", "pip", "install", *packages])
    if res.returncode != 0:
        print("      default PyPI failed, retrying with Tsinghua mirror ...")
        res = run([sys.executable, "-m", "pip", "install", "-i", TSINGHUA_MIRROR, *packages])
    return res


def format_mcp_toml_block(python_exe: str, parent_dir: Path) -> str:
    """Emit a TOML-safe [mcp_servers.electrocat_kb] block (handles single quotes & backslashes)."""
    return (
        "\n[mcp_servers.electrocat_kb]\n"
        f"command = {json.dumps(python_exe)}\n"
        'args = ["-m", "electrocat_kb.mcp_server.server"]\n'
        "\n[mcp_servers.electrocat_kb.env]\n"
        'PYTHONIOENCODING = "utf-8"\n'
        f"PYTHONPATH = {json.dumps(str(parent_dir))}\n"
    )


def _strip_existing_mcp_block(text: str) -> str:
    """Remove existing [mcp_servers.electrocat_kb] and [mcp_servers.electrocat_kb.env] sections.

    Preserves all unrelated sections, including table headers with trailing
    comments (`[custom] # keep`) and array-of-tables headers (`[[custom]]`).
    """
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    skipping = False
    for line in lines:
        m = re.match(r"^\s*\[\[?([^\]]+)\]\]?\s*(?:#.*)?$", line)
        if m:
            sec = m.group(1).strip()
            skipping = sec in {"mcp_servers.electrocat_kb", "mcp_servers.electrocat_kb.env"}
            if skipping:
                continue
        if not skipping:
            out.append(line)
    return "".join(out).rstrip() + "\n"


def _strip_target_mcp(data: dict) -> dict:
    """Return a shallow-copied config dict excluding mcp_servers.electrocat_kb for equality checks."""
    import copy

    d = copy.deepcopy(data)
    ms = d.get("mcp_servers")
    if isinstance(ms, dict):
        ms.pop("electrocat_kb", None)
        if not ms:
            d.pop("mcp_servers", None)
    return d


def _existing_config_entry(text: str) -> tuple[str | None, str | None]:
    if tomllib is None:
        return None, None
    try:
        data = tomllib.loads(text)
    except Exception:
        return None, None
    entry = ((data.get("mcp_servers") or {}).get("electrocat_kb") or {})
    return (entry.get("command"), (entry.get("env") or {}).get("PYTHONPATH"))


def step_preflight() -> None:
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10+ required.")
    for rel in ("data/kb.sqlite", "data/vectors_fp16.npy", "data/vector_meta.json", "skill/SKILL.md",
                "maintenance/__main__.py", "maintenance/ingestion.py", "maintenance/release.py",
                "maintenance/discover.py", "maintenance/acquire.py", "maintenance/runtime.py"):
        if not (PACKAGE / rel).is_file():
            raise SystemExit(f"Missing required package file: {rel}. Unpack the full package first.")
    onnx_files = list((PACKAGE / "models").rglob("*.onnx"))
    print(f"Preflight OK: found {len(onnx_files)} offline ONNX model file(s) in models/.")


def step_dependencies() -> None:
    print("[1/4] Installing Python dependencies ...")
    res = _pip_install(CORE_DEPS)
    if res.returncode != 0:
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise SystemExit("Core pip install failed; check Python/network and re-run.")
    print("      core dependencies OK")

    fe_res = _pip_install(["fastembed==0.10.0"])
    if fe_res.returncode != 0:
        print(fe_res.stderr[-1200:])
        raise SystemExit("Install fastembed and onnxruntime for personal import and incremental indexing.")
    else:
        print("      fastembed (offline semantic vector + reranker) OK")


def register_via_config(*, config_path: Path = CONFIG, update: bool = False, parent_dir: Path = PARENT, python_exe: str = sys.executable) -> bool:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    text = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    orig_data = None
    if tomllib is not None and text.strip():
        orig_data = tomllib.loads(text)
    if "[mcp_servers.electrocat_kb]" in text:
        existing_cmd, existing_pp = _existing_config_entry(text)
        same_dir = bool(existing_pp and Path(existing_pp).resolve() == parent_dir.resolve())
        same_py = bool(existing_cmd and existing_cmd == python_exe)
        if same_dir and same_py:
            print(f"      config.toml already points to this package and Python ({parent_dir}); keeping it.")
            return True
        if not update:
            print(f"      WARNING: config.toml already has electrocat_kb pointing to: {existing_pp or '(unknown)'} (python={existing_cmd or '(unknown)'})")
            print(f"               Target package is: {parent_dir} (python={python_exe})")
            print("               Keeping existing entry. Re-run with --update to switch.")
            return False
        if config_path.exists():
            shutil.copy2(config_path, config_path.with_suffix(".toml.bak-electrocat"))
        text = _strip_existing_mcp_block(text)
    elif config_path.exists():
        backup = config_path.with_suffix(".toml.bak-electrocat")
        shutil.copy2(config_path, backup)
        print(f"      config backed up to {backup}")

    new_text = text.rstrip() + ("\n" if text.strip() else "") + format_mcp_toml_block(python_exe, parent_dir)
    # Validate generated TOML AND assert zero unintended changes to all unrelated config sections!
    if tomllib is not None:
        new_data = tomllib.loads(new_text)
        if orig_data is not None and _strip_target_mcp(orig_data) != _strip_target_mcp(new_data):
            raise RuntimeError(
                "Refusing to overwrite config.toml: unrelated sections or arrays would be modified!"
            )
    config_path.write_text(new_text, encoding="utf-8")
    print(f"      MCP registered in {config_path} -> {parent_dir} (python={python_exe})")
    return True


_LAST_CLI_KEPT_OTHER = False


def register_via_cli(*, update: bool = False) -> bool:
    global _LAST_CLI_KEPT_OTHER
    _LAST_CLI_KEPT_OTHER = False
    codex = shutil.which("codex")
    if not codex:
        return False

    # Prefer structured JSON output because plain `codex mcp get` masks PYTHONPATH with *****
    found_existing = False
    matched_target = False
    j_res = run([codex, "mcp", "get", "electrocat_kb", "--json"])
    if j_res.returncode == 0:
        try:
            data = json.loads(j_res.stdout or "")
            found_existing = True
            tr = data.get("transport") or {}
            enabled = data.get("enabled", True)
            env_pp = (tr.get("env") or {}).get("PYTHONPATH")
            cmd = tr.get("command")
            c_args = tr.get("args")
            pp_ok = bool(env_pp and Path(env_pp).resolve() == PARENT.resolve())
            matched_target = (
                enabled is not False
                and pp_ok
                and cmd == sys.executable
                and c_args == ["-m", "electrocat_kb.mcp_server.server"]
            )
        except Exception:
            found_existing = False

    if not found_existing:
        existing = run([codex, "mcp", "get", "electrocat_kb"])
        if existing.returncode == 0 and "electrocat_kb" in (existing.stdout or ""):
            found_existing = True
            out = existing.stdout or ""
            if "PYTHONPATH=*****" in out and CONFIG.exists():
                cfg_cmd, cfg_pp = _existing_config_entry(CONFIG.read_text(encoding="utf-8"))
                matched_target = bool(
                    cfg_pp
                    and Path(cfg_pp).resolve() == PARENT.resolve()
                    and cfg_cmd == sys.executable
                )
            else:
                matched_target = (str(PARENT) in out and sys.executable in out)

    if found_existing:
        if matched_target:
            print("      codex MCP already points to this package and Python; keeping it.")
            return True
        if not update:
            print("      WARNING: codex MCP 'electrocat_kb' already exists and points to another path or Python.")
            print("               Re-run with --update (or run: codex mcp remove electrocat_kb) to switch.")
            _LAST_CLI_KEPT_OTHER = True
            return False
        run([codex, "mcp", "remove", "electrocat_kb"])

    result = run([
        codex, "mcp", "add", "electrocat_kb",
        "--env", f"PYTHONPATH={PARENT}",
        "--env", "PYTHONIOENCODING=utf-8",
        "--", sys.executable, "-m", "electrocat_kb.mcp_server.server",
    ])
    if result.returncode != 0:
        print(result.stderr[-1500:])
        return False
    print(f"      MCP registered via codex CLI -> {PARENT}")
    return True


def _is_owned_plain_skill_dir(path: Path) -> bool:
    """True only if path is a plain directory exclusively containing ElectroCat SKILL.md."""
    try:
        entries = list(path.iterdir())
    except OSError:
        return False
    if len(entries) != 1 or entries[0].name != "SKILL.md" or not entries[0].is_file():
        return False
    try:
        txt = entries[0].read_text(encoding="utf-8")
    except OSError:
        return False
    return "name: electrocat" in txt[:300]


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    if os.name == "nt":
        try:
            return bool(path.lstat().st_file_attributes & 0x400)
        except OSError:
            return False
    return False


def step_mcp(*, update: bool = False) -> bool:
    print("[3/4] Registering Codex MCP server ...")
    if register_via_cli(update=update):
        return True
    if _LAST_CLI_KEPT_OTHER:
        return False
    return register_via_config(update=update)


def step_skill(*, update: bool = False) -> bool:
    print("[4/4] Linking skill into Codex skills directory ...")
    SKILL_DST.parent.mkdir(parents=True, exist_ok=True)
    if SKILL_DST.exists() or SKILL_DST.is_symlink():
        try:
            same = SKILL_DST.resolve() == SKILL_SRC.resolve()
        except OSError:
            same = False
        if same:
            print(f"      {SKILL_DST} already links to this package.")
            return True
        if not update:
            print(f"      WARNING: {SKILL_DST} already exists (target: {SKILL_DST.resolve()}). Keeping it.")
            print("               Re-run with --update to replace.")
            return False
        if _is_link_or_junction(SKILL_DST):
            os.rmdir(SKILL_DST) if (os.name == "nt" and not SKILL_DST.is_symlink()) else SKILL_DST.unlink()
        elif _is_owned_plain_skill_dir(SKILL_DST):
            backup = SKILL_DST.with_name(f"electrocat.bak-{time.strftime('%Y%m%d-%H%M%S')}")
            shutil.copytree(SKILL_DST, backup)
            shutil.rmtree(SKILL_DST)
            print(f"      backed up previous skill folder to {backup}")
        else:
            print(f"      ERROR: {SKILL_DST} is a plain directory containing unrecognized files; refusing to delete it.")
            print("             Please back it up or rename it manually, then re-run.")
            return False
    if os.name == "nt":
        try:
            import _winapi
            _winapi.CreateJunction(str(SKILL_SRC), str(SKILL_DST))
            print("      junction created.")
            return True
        except Exception:
            pass
    else:
        try:
            SKILL_DST.symlink_to(SKILL_SRC, target_is_directory=True)
            print("      symlink created.")
            return True
        except OSError:
            pass
    shutil.copytree(SKILL_SRC, SKILL_DST)
    print("      copied skill folder instead (works the same).")
    return True


def step_smoke_test() -> None:
    print("[2/4] Checking local indexing, CLI and MCP stdio ...")
    env = dict(os.environ, PYTHONPATH=str(PARENT), PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", ELECTROCAT_ENABLE_WEB="0")
    probe = run([sys.executable, "-m", "electrocat_kb.maintenance", "selftest"], env=env, cwd=str(PARENT), timeout=180)
    if probe.returncode:
        raise SystemExit("Maintenance check failed: " + (probe.stderr + probe.stdout)[-1200:])
    print("  Maintenance OK:", probe.stdout.strip())
    res = run([sys.executable, "-m", "electrocat_kb.cli", "smoke"], env=env, cwd=str(PARENT), timeout=180)
    if res.returncode != 0:
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise SystemExit("CLI smoke test failed; see error above.")
    print(res.stdout.strip())

    # Real stdio MCP check: initialize + ping + tools/list (no ingest by default)
    reqs = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "install-smoke", "version": "1.0"}}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
    ]) + "\n"
    p = subprocess.run(
        [sys.executable, "-m", "electrocat_kb.mcp_server.server"],
        input=reqs, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, cwd=str(PARENT), timeout=60,
    )
    if p.returncode != 0:
        print(p.stderr[-1500:])
        raise SystemExit("MCP stdio smoke test exited non-zero.")
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    if len(lines) != 3:
        raise SystemExit(f"MCP stdio expected 3 responses (no response for notification), got {len(lines)}: {lines}")
    r_init, r_ping, r_list = (json.loads(l) for l in lines)
    assert r_init["result"]["serverInfo"]["name"] == "electrocat-kb", f"bad init: {r_init}"
    assert r_ping.get("result") == {}, f"bad ping: {r_ping}"
    t_names = [t["name"] for t in r_list["result"]["tools"]]
    assert "ingest" not in t_names, f"unexpected ingest tool in read-only build: {t_names}"
    print(f"  MCP stdio OK: protocol={r_init['result']['protocolVersion']}, tools={t_names}")


def format_antigravity_mcp_entry(python_exe: str, parent_dir: Path) -> dict:
    """Emit an Antigravity mcp_config.json entry for electrocat_kb."""
    return {
        "command": python_exe,
        "args": ["-m", "electrocat_kb.mcp_server.server"],
        "env": {
            "PYTHONPATH": str(parent_dir),
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "ELECTROCAT_ENABLE_WEB": "0",
        },
    }


def _strip_target_agy_mcp(data: dict) -> dict:
    """Return a deep-copied Antigravity config dict excluding mcpServers.electrocat_kb."""
    import copy

    d = copy.deepcopy(data)
    ms = d.get("mcpServers")
    if isinstance(ms, dict):
        ms.pop("electrocat_kb", None)
        if not ms:
            d.pop("mcpServers", None)
    return d


def register_antigravity_mcp(
    *,
    config_path: Path = AGY_MCP_CONFIG,
    update: bool = False,
    parent_dir: Path = PARENT,
    python_exe: str = sys.executable,
) -> bool:
    import copy

    config_path.parent.mkdir(parents=True, exist_ok=True)
    raw = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    if raw.strip():
        try:
            orig_data = json.loads(raw)
        except json.JSONDecodeError as exc:
            print(f"      ERROR: {config_path} contains invalid JSON ({exc}); refusing to overwrite.")
            return False
        if not isinstance(orig_data, dict):
            print(f"      ERROR: {config_path} root must be a JSON object; refusing to overwrite.")
            return False
    else:
        orig_data = {}

    existing_servers = orig_data.get("mcpServers")
    if existing_servers is None:
        existing_servers = {}
    elif not isinstance(existing_servers, dict):
        print(f"      ERROR: {config_path} field 'mcpServers' must be a JSON object; refusing to overwrite.")
        return False

    target_entry = format_antigravity_mcp_entry(python_exe, parent_dir)
    if "electrocat_kb" in existing_servers:
        existing = existing_servers["electrocat_kb"]
        ex_env = existing.get("env") if isinstance(existing, dict) else None
        ex_pp = ex_env.get("PYTHONPATH") if isinstance(ex_env, dict) else None
        try:
            same_dir = bool(ex_pp and Path(ex_pp).resolve() == parent_dir.resolve())
        except OSError:
            same_dir = False
        exact_match = (
            isinstance(existing, dict)
            and existing.get("command") == python_exe
            and existing.get("args") == target_entry["args"]
            and same_dir
            and ex_env == target_entry["env"]
        )
        if exact_match:
            print(f"      Antigravity mcp_config.json already points to this package and Python ({parent_dir}); keeping it.")
            return True
        if not update:
            print(f"      WARNING: {config_path} already has electrocat_kb pointing to: {ex_pp or '(unknown)'} (python={existing.get('command') if isinstance(existing, dict) else '(unknown)'})")
            print(f"               Target package is: {parent_dir} (python={python_exe})")
            print("               Keeping existing entry. Re-run with --update to switch.")
            return False

    if config_path.exists() and raw.strip():
        backup = config_path.with_suffix(".json.bak-electrocat")
        shutil.copy2(config_path, backup)
        print(f"      Antigravity MCP config backed up to {backup}")

    new_data = copy.deepcopy(orig_data)
    new_data.setdefault("mcpServers", {})["electrocat_kb"] = target_entry
    if _strip_target_agy_mcp(orig_data) != _strip_target_agy_mcp(new_data):
        raise RuntimeError(
            "Refusing to overwrite mcp_config.json: unrelated MCP servers or keys would be modified!"
        )
    config_path.write_text(json.dumps(new_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"      Antigravity MCP registered in {config_path} -> {parent_dir} (python={python_exe})")
    return True


def step_antigravity_mcp(*, update: bool = False) -> bool:
    print("[3/4] Registering Antigravity MCP server ...")
    return register_antigravity_mcp(update=update)


def step_antigravity_skill(*, skill_dst: Path = AGY_SKILL_DST, update: bool = False) -> bool:
    print("[4/4] Copying skill into Antigravity skills directory ...")
    skill_dst.parent.mkdir(parents=True, exist_ok=True)
    if skill_dst.exists() or skill_dst.is_symlink():
        if not _is_link_or_junction(skill_dst) and _is_owned_plain_skill_dir(skill_dst):
            if (skill_dst / "SKILL.md").read_bytes() == (SKILL_SRC / "SKILL.md").read_bytes():
                print(f"      {skill_dst} is already up to date.")
                return True
            if not update:
                print(f"      WARNING: {skill_dst} already exists with different content. Keeping it.")
                print("               Re-run with --update to replace.")
                return False
            # Back up outside skills/ so Antigravity never discovers duplicate skills
            backup = skill_dst.parent.parent / f"electrocat-skill.bak-{time.strftime('%Y%m%d-%H%M%S')}"
            shutil.copytree(skill_dst, backup)
            shutil.rmtree(skill_dst)
            print(f"      backed up previous skill folder to {backup}")
        elif _is_link_or_junction(skill_dst):
            if not update:
                print(f"      WARNING: {skill_dst} is an existing link/junction. Keeping it.")
                print("               Re-run with --update to replace with a physical copy.")
                return False
            os.rmdir(skill_dst) if (os.name == "nt" and not skill_dst.is_symlink()) else skill_dst.unlink()
        else:
            print(f"      ERROR: {skill_dst} is a plain directory containing unrecognized files; refusing to delete it.")
            print("             Please back it up or rename it manually, then re-run.")
            return False
    shutil.copytree(SKILL_SRC, skill_dst)
    print(f"      skill copied to {skill_dst}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--client",
        choices=("codex", "antigravity", "all"),
        default="codex",
        help="Target client to configure (default: codex)",
    )
    ap.add_argument("--update", action="store_true", help="Replace existing registration/skill pointing elsewhere")
    ap.add_argument("--skip-deps", action="store_true", help="Skip pip install step")
    args = ap.parse_args()

    step_preflight()
    if not args.skip_deps:
        step_dependencies()
    from prepare_models import prepare
    prepare()
    step_smoke_test()

    ok = True
    if args.client in ("codex", "all"):
        mcp_ok = step_mcp(update=args.update)
        skill_ok = step_skill(update=args.update)
        ok = ok and mcp_ok and skill_ok
    if args.client in ("antigravity", "all"):
        agy_mcp_ok = step_antigravity_mcp(update=args.update)
        agy_skill_ok = step_antigravity_skill(update=args.update)
        ok = ok and agy_mcp_ok and agy_skill_ok

    if ok:
        print("\nElectroCat 1.2.0 installed. 电子猫 · 存进电子猫 · 更新电子猫")
        if args.client in ("codex", "all"):
            print("  Codex: Restart Codex (or open a NEW chat), then try:")
            print("    电子猫 恒电位显式水 Cu CO2RR 阳离子")
        if args.client in ("antigravity", "all"):
            print("  Antigravity: Restart Antigravity (or open a NEW chat) and check Additional Options (...) > MCP Servers, then try:")
            print("    电子猫 恒电位显式水 Cu CO2RR 阳离子")
    else:
        raise SystemExit(
            "\nInstall paused: existing MCP registration or skill directory was preserved for safety (see warnings above)."
        )


if __name__ == "__main__":
    main()
