#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="symlink"
INSTALL_CLI=1

for arg in "$@"; do
  case "$arg" in
    --copy) MODE="copy" ;;
    --no-cli) INSTALL_CLI=0 ;;
    -h|--help)
      echo "Usage: ./install.sh [--copy] [--no-cli]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

# 1. Install skills FIRST so PEP 668 or offline pip issues never leave 0 skills installed.
SKILLS=(kaze-bringup kaze-roofline kaze-optimize kaze-explore)
HARNESSES=("$HOME/.claude" "$HOME/.agents" "$HOME/.gemini/config")

for harness in "${HARNESSES[@]}"; do
  mkdir -p "$harness/skills"
  for skill in "${SKILLS[@]}"; do
    src="$REPO_DIR/skills/$skill"
    dst="$harness/skills/$skill"
    if [ ! -d "$src" ]; then
      continue
    fi
    if [ "$MODE" = "symlink" ]; then
      if [ -e "$dst" ] && [ ! -L "$dst" ]; then
        echo "[kaze-skills] skip $dst (existing non-symlink directory; remove manually or pass --copy)"
        continue
      fi
      ln -sfn "$src" "$dst"
      echo "[kaze-skills] linked $dst -> $src"
    else
      rm -rf "$dst"
      mkdir -p "$dst"
      cp -R "$src/." "$dst/"
      echo "[kaze-skills] copied $src -> $dst"
    fi
  done
done

# 2. Install kaze-kit CLI (uv tool first, else isolated venv immune to PEP 668 EXTERNALLY-MANAGED).
if [ "$INSTALL_CLI" -eq 1 ]; then
  CLI_INSTALLED=0
  if command -v uv >/dev/null 2>&1; then
    echo "[kaze-skills] Installing kaze-kit CLI via uv tool install -e ..."
    if uv tool install --force -e "$REPO_DIR"; then
      CLI_INSTALLED=1
    else
      echo "[kaze-skills] Warning: uv tool install failed; falling back to isolated python3 venv..." >&2
    fi
  fi
  if [ "$CLI_INSTALLED" -eq 0 ] && command -v python3 >/dev/null 2>&1; then
    VENV_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/kaze-skills/venv"
    BIN_DIR="$HOME/.local/bin"
    echo "[kaze-skills] Installing kaze-kit CLI into isolated venv ($VENV_DIR) ..."
    mkdir -p "$(dirname "$VENV_DIR")" "$BIN_DIR"
    VENV_OK=1
    if [ ! -x "$VENV_DIR/bin/python" ]; then
      if ! python3 -m venv --system-site-packages "$VENV_DIR" 2>/dev/null && ! python3 -m venv "$VENV_DIR"; then
        rm -rf "$VENV_DIR"
        VENV_OK=0
      fi
    fi
    if [ "$VENV_OK" -eq 1 ]; then
      if "$VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e "$REPO_DIR" >/dev/null 2>&1; then
        ln -sfn "$VENV_DIR/bin/kaze-kit" "$BIN_DIR/kaze-kit"
        echo "[kaze-skills] linked $BIN_DIR/kaze-kit -> $VENV_DIR/bin/kaze-kit"
        CLI_INSTALLED=1
      elif "$VENV_DIR/bin/python" -m pip install --no-deps -e "$REPO_DIR" >/dev/null 2>&1 \
        || "$VENV_DIR/bin/python" -m pip install -e "$REPO_DIR"; then
        ln -sfn "$VENV_DIR/bin/kaze-kit" "$BIN_DIR/kaze-kit"
        echo "[kaze-skills] linked $BIN_DIR/kaze-kit -> $VENV_DIR/bin/kaze-kit"
        CLI_INSTALLED=1
      fi
    fi
  fi
  if [ "$CLI_INSTALLED" -eq 0 ]; then
    echo "[kaze-skills] Error: kaze-kit CLI install failed (missing uv/python3 or offline setuptools/venv). Skills are installed; re-run with --no-cli or install uv." >&2
    exit 1
  fi
fi

echo "[kaze-skills] Done. Verify with: kaze-kit --help"
