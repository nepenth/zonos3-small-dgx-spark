#!/usr/bin/env bash
# Generic structural privacy & secret scanner for public repositories.
# Safe to commit: contains zero literal personal/private strings.
# Automatically loads extra local literal patterns (one regex/line) from:
#   - .privacy-blocklist.local (repo-local, gitignored)
#   - ~/.config/git/privacy-blocklist (user-global, untracked)
set -euo pipefail

MODE="staged"
if [[ "${1:-}" == "--all" ]]; then
    MODE="all"
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

python3 - "$MODE" <<'PY'
import ipaddress
import os
import re
import subprocess
import sys
from pathlib import Path

mode = sys.argv[1]
errors: list[str] = []

def run_git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, errors="replace")

# 1. Check git commit identity when committing locally (staged mode)
if mode == "staged":
    user_name = run_git("config", "--get", "user.name").strip()
    user_email = run_git("config", "--get", "user.email").strip()
    if user_email and not user_email.endswith("@users.noreply.github.com"):
        errors.append(f"Git user.email is not a GitHub noreply address: {user_email}")

# 2. Collect target files
if mode == "all":
    files = [f for f in run_git("ls-files").splitlines() if f]
else:
    files = [
        f
        for f in run_git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
        if f
    ]

# 3. Load optional local untracked literal blocklists
local_patterns: list[tuple[str, re.Pattern[str]]] = []
for candidate in (
    Path(".privacy-blocklist.local"),
    Path.home() / ".config" / "git" / "privacy-blocklist",
):
    if candidate.is_file():
        for raw in candidate.read_text(errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            local_patterns.append((f"local blocklist ({line})", re.compile(line, re.IGNORECASE)))

# Check git author name against local blocklist in staged mode
if mode == "staged" and local_patterns:
    user_name = run_git("config", "--get", "user.name").strip()
    for label, pat in local_patterns:
        if pat.search(user_name):
            errors.append(f"Git user.name '{user_name}' matched {label}")

# 4. Generic structural patterns (safe to keep public)
HOME_PATH_RE = re.compile(r"/home/(?!<user>|user\b|ubuntu\b|runner\b|example\b)[a-z_][a-z0-9_-]{1,31}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b|example\.(?:com|org|net)\b|localhost\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_RE = re.compile(
    r"(?:"
    r"gh[pousr]_[A-Za-z0-9]{20,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN (?:RSA |EC |ED25519 |OPENSSH )?PRIVATE KEY-----"
    r")"
)
IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
IPV6_FULL_RE = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b")

SKIP_SELF = {"scripts/check-privacy.sh", ".githooks/pre-commit", ".github/workflows/privacy-guard.yml"}

for rel in files:
    # Flag site-specific overlay paths
    if rel.startswith("sites/") and not rel.startswith("sites/example/"):
        errors.append(f"{rel}: site-specific overlay path under sites/ (use sites/example/ instead)")
    for label, pat in local_patterns:
        if pat.search(rel):
            errors.append(f"{rel}: filename matched {label}")

    if rel in SKIP_SELF:
        continue
    path = Path(rel)
    if not path.is_file():
        continue
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        continue  # binary
    text = data.decode("utf-8", errors="replace")

    for lineno, line in enumerate(text.splitlines(), 1):
        # Skip upstream diff context lines in .patch files for personal-email/author headers? No, patches shouldn't leak user info either.
        if HOME_PATH_RE.search(line):
            errors.append(f"{rel}:{lineno}: hardcoded /home/<user> path: {line.strip()[:120]}")
        if SECRET_RE.search(line):
            errors.append(f"{rel}:{lineno}: potential secret/token detected")
        # Email check (ignore git patch author headers from upstream contributors if needed? Flag all non-noreply in docs/configs)
        if not rel.endswith(".patch"):
            for m in EMAIL_RE.finditer(line):
                errors.append(f"{rel}:{lineno}: non-noreply email address '{m.group(0)}'")
        # Public / routable IPv4 check (allow RFC1918, loopback, link-local, 0.0.0.0, documentation nets, version-like strings skipped by ipaddress)
        for m in IPV4_RE.finditer(line):
            cand = m.group(1)
            # Ignore dotted software/schema versions like 2026.06.0.1 or 5.3.0.0 preceded/followed by v/:/-
            start = m.start(1)
            if start > 0 and line[start - 1] in ("v", "V", "."):
                continue
            try:
                ip = ipaddress.IPv4Address(cand)
            except ValueError:
                continue
            if not (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_unspecified
                or ip.is_reserved
                or ip.is_multicast
                or cand.startswith(("192.0.2.", "198.51.100.", "203.0.113."))
            ):
                errors.append(f"{rel}:{lineno}: public/routable IPv4 address '{cand}'")
        # Non-synthetic full IPv6 check (allow IPv4-mapped ::ffff:*, all-zeros::1, fe80::1, documentation 2001:db8:*)
        for m in IPV6_FULL_RE.finditer(line):
            addr = m.group(0).lower()
            if addr.startswith("0000:0000:0000:0000:0000:ffff:"):
                continue
            if addr in (
                "fe80:0000:0000:0000:0000:0000:0000:0001",
                "fe80:0000:0000:0000:0200:00ff:fe00:0001",
                "0000:0000:0000:0000:0000:0000:0000:0001",
                "0000:0000:0000:0000:0000:0000:0000:0000",
            ):
                continue
            if addr.startswith("2001:0db8:"):
                continue
            errors.append(f"{rel}:{lineno}: non-synthetic IPv6 address '{addr}'")
        for label, pat in local_patterns:
            if pat.search(line):
                errors.append(f"{rel}:{lineno}: matched {label}: {line.strip()[:120]}")

if errors:
    print(f"PRIVACY GUARD FAILED ({len(errors)} issue(s)):", file=sys.stderr)
    for err in errors[:50]:
        print(f"  - {err}", file=sys.stderr)
    if len(errors) > 50:
        print(f"  ... and {len(errors) - 50} more", file=sys.stderr)
    sys.exit(1)

print(f"Privacy guard passed ({len(files)} file(s) checked, {len(local_patterns)} local rule(s)).")
PY
