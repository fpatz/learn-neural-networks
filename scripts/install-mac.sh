#!/bin/bash
# Neural Network Playground – install / update / start on a Mac.
#
# First time (paste into the Terminal app):
#   curl -fsSL https://raw.githubusercontent.com/fpatz/learn-neural-networks/main/scripts/install-mac.sh | bash
#
# After that: double-click "Neural Network Playground" on the Desktop.
#
# Safe to run again at any time: it only installs what is missing, fetches the
# newest version of the project if there is one, and opens the browser.
# Needs nothing but what every Mac has (curl, tar): no git, no Xcode, no admin password.
#
# Settings (optional environment variables):
#   LNN_GITHUB  GitHub project "owner/name"     LNN_BRANCH  branch (default: main)
#   LNN_DIR     where to put it (default: ~/learn-neural-networks)
#   LNN_PORT    local port (default: 5050)      LNN_PAGE    page to open (default: /, the welcome page)

# Everything lives in main(), which is only called on the last line: bash then reads the
# whole file before running anything – important because the script replaces itself
# when it updates the project, and may be piped from curl.
main() {
  set -euo pipefail

  local GITHUB="${LNN_GITHUB:-fpatz/learn-neural-networks}"
  local BRANCH="${LNN_BRANCH:-main}"
  local DIR="${LNN_DIR:-$HOME/learn-neural-networks}"
  local PORT="${LNN_PORT:-5050}"
  local URL="http://127.0.0.1:${PORT}${LNN_PAGE:-/}"
  local VERSION_URL="${LNN_VERSION_URL:-https://api.github.com/repos/$GITHUB/commits/$BRANCH}"

  [[ "$(uname -s)" == "Darwin" ]] || fail "This script is for macOS."

  # ------------------------------------------------------------ already running?
  if curl -fs -o /dev/null --max-time 2 "$URL"; then
    say "The playground is already running – opening the browser."
    open "$URL"
    return 0
  fi

  # ------------------------------------------------------------ 1. uv (Python + packages)
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    say "Step 1/3: installing uv (it takes care of Python)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    command -v uv >/dev/null 2>&1 || fail "uv could not be installed – is the internet connected?"
  else
    say "Step 1/3: uv is already installed ✓"
  fi

  # ------------------------------------------------------------ 2. the project
  if [[ -d "$DIR/.git" ]]; then
    # a developer checkout: leave it to git
    say "Step 2/3: updating the git checkout in $DIR"
    git -C "$DIR" pull --ff-only --quiet || note "Could not update – starting the version you have."
  else
    say "Step 2/3: checking for the newest version of the project"
    local latest current=""
    latest="$(curl -fsSL --max-time 15 -H "Accept: application/vnd.github.sha" "$VERSION_URL" 2>/dev/null || true)"
    [[ -f "$DIR/.version" ]] && current="$(cat "$DIR/.version")"
    if [[ -z "$latest" ]]; then
      [[ -n "$current" ]] || fail "Could not reach GitHub ($GITHUB) – is the internet connected?"
      note "GitHub is not reachable – starting the version you have."
    elif [[ "$latest" == "$current" ]]; then
      note "You have the newest version ✓"
    else
      if [[ -e "$DIR" && -z "$current" ]]; then
        fail "$DIR exists but was not made by this script. Move it away (or set LNN_DIR) and run again."
      fi
      note "Downloading ${latest:0:7} …"
      install_project "${LNN_TARBALL_URL:-https://codeload.github.com/$GITHUB/tar.gz/$latest}" "$DIR"
      printf '%s\n' "$latest" >"$DIR/.version"
    fi
  fi

  cd "$DIR"
  note "Preparing Python and the packages (only slow the first time) …"
  uv sync --quiet || fail "Installing the Python packages failed."

  # A double-clickable launcher on the Desktop (created locally, so macOS does not block it).
  local launcher="$HOME/Desktop/Neural Network Playground.command"
  if [[ -d "$HOME/Desktop" && ! -e "$launcher" ]]; then
    {
      printf '#!/bin/bash\n'
      printf '# Starts (and updates) the Neural Network Playground.\n'
      printf 'exec bash %q\n' "$DIR/scripts/install-mac.sh"
    } >"$launcher" 2>/dev/null && chmod +x "$launcher" && note "Created a launcher on the Desktop: «Neural Network Playground»." || true
  fi

  # ------------------------------------------------------------ 3. start + browser
  say "Step 3/3: starting the playground"
  note "The browser opens by itself in a moment: $URL"
  note "Keep this window open while you use it. To stop: close this window (or press Ctrl+C)."
  (
    for _ in $(seq 1 120); do
      if curl -fs -o /dev/null --max-time 1 "$URL"; then
        open "$URL"
        exit 0
      fi
      sleep 0.5
    done
  ) &
  exec uv run --quiet learn-neural-networks --port "$PORT" </dev/null
}

# Download the project as a .tar.gz and put it in place, keeping the downloaded
# datasets, own drawings (data/) and the Python environment (.venv) of an older version.
install_project() {
  local url="$1" dir="$2"
  local tmp="$dir.download"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  curl -fsSL --max-time 300 "$url" | tar -xz -C "$tmp" --strip-components 1 \
    || { rm -rf "$tmp"; fail "The download failed – is the internet connected?"; }
  [[ -f "$tmp/pyproject.toml" ]] || { rm -rf "$tmp"; fail "The download does not look like the project."; }
  if [[ -d "$dir" ]]; then
    local keep
    for keep in data .venv; do
      [[ -e "$dir/$keep" ]] && mv "$dir/$keep" "$tmp/$keep"
    done
    rm -rf "$dir"
  fi
  mv "$tmp" "$dir"
}

say() { printf '\n\033[1;35m▶ %s\033[0m\n' "$*"; }
note() { printf '  %s\n' "$*"; }
fail() {
  printf '\n\033[1;31m✖ %s\033[0m\n' "$*" >&2
  exit 1
}

main "$@"
