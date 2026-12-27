"""Tightened secret scanner: catches real credentials without mangling scientific prose."""
from __future__ import annotations

import re

# Matches real dotted-quad IPv4s while excluding software versions like
# "ORCA 5.0.4.161" and academic section numbers like "2.2.2.1. MOF/Metal".
_IPV4_RE = re.compile(
    r"(?<!\w)(?<!version\s)(?<!ORCA\s)(?<!VASP\s)(?<!beamline\s)(?<!Figure\s)(?<!Scheme\s)(?<!section\s)"
    r"((?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![.\d])"
)
_SECTION_CONTEXT_RE = re.compile(
    r"(?:^\s*\d+\.\d+\.\d+\.\d+\.?\s+[A-Z]|(?i:(?:section|figure|scheme|table|version|orca|vasp|beamline)\s+\d+\.\d+\.\d+\.\d+))"
)

PATTERNS = [
    r"(?i)\b(?:password|passwd|pwd|secret|token|api[_-]?key)\s*[:=]\s*\S+",
    r"(?i)\bsshpass\s+-p\s*\S+",
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    r"(?i)\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    # Require explicit prefix separator so normal English words (skepticism, skeleton) never match
    r"\b(?:sk|ghp|gho|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{8,}",
    r"(?i)\b(?:ssh|scp|sftp)\s+\S+@\S+",
    # Require assignment delimiter (= or :) so "host metal", "ghost atoms", "PRODRG server" never match
    r"(?i)\b(?:server|host|hostname|用户名|账号|密码|登录名)\s*[:=：]\s*[^\s，,。;；]{3,}",
]


def scan_text(text: str) -> list[str]:
    hits: list[str] = []
    for pat in PATTERNS:
        if re.search(pat, text):
            hits.append(pat)
    # Check IPv4 line-by-line so academic 4-level headings/versions do not trigger
    for line in text.splitlines():
        m = _IPV4_RE.search(line)
        if not m:
            continue
        if _SECTION_CONTEXT_RE.search(line):
            continue
        # Only flag obvious private/routable host IPs or lines with network context
        ip = m.group(0)
        octets = [int(x) for x in ip.split(".")]
        is_private_or_loop = (
            octets[0] == 10
            or octets[0] == 127
            or (octets[0] == 192 and octets[1] == 168)
            or (octets[0] == 172 and 16 <= octets[1] <= 31)
        )
        has_net_ctx = bool(re.search(r"(?i)\b(?:ssh|login|node|ip|server|host|port|connect|cluster|addr)\b", line))
        if is_private_or_loop or has_net_ctx:
            hits.append("ipv4_address")
            break
    return hits
