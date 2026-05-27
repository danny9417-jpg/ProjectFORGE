#!/usr/bin/env bash
# install.sh — Project FORGE installer for Ubuntu 24.04+
#
# Sets up Python deps (with the CUDA 12.8 PyTorch wheel for Blackwell GPUs),
# installs the desktop launcher and icon, and refreshes the application
# database so "Project FORGE" appears in the activities menu.
#
# Run from the project root:
#     chmod +x install.sh && ./install.sh

set -u
set -o pipefail

# ---------------------------------------------------------------------------
# Pretty output
# ---------------------------------------------------------------------------

if [ -t 1 ]; then
    C_HEAD="\033[1;33m"   # bold yellow
    C_OK="\033[1;32m"     # bold green
    C_WARN="\033[1;31m"   # bold red
    C_DIM="\033[2m"       # dim
    C_END="\033[0m"
else
    C_HEAD=""; C_OK=""; C_WARN=""; C_DIM=""; C_END=""
fi

section() {
    printf "\n${C_HEAD}== %s ==${C_END}\n" "$1"
}

ok() {
    printf "${C_OK}[ok]${C_END}   %s\n" "$1"
}

warn() {
    printf "${C_WARN}[warn]${C_END} %s\n" "$1"
}

fail() {
    printf "${C_WARN}[fail]${C_END} %s\n" "$1"
    exit 1
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ICON_SRC="${PROJECT_ROOT}/assets/icon.png"
DESKTOP_SRC="${PROJECT_ROOT}/ProjectFORGE.desktop"

ICON_DST_DIR="${HOME}/.local/share/icons"
ICON_DST="${ICON_DST_DIR}/project-forge.png"
DESKTOP_DST_DIR="${HOME}/.local/share/applications"
DESKTOP_DST="${DESKTOP_DST_DIR}/ProjectFORGE.desktop"

# ---------------------------------------------------------------------------
# Step 1: Python 3.10+
# ---------------------------------------------------------------------------

section "Python 3.10+ check"

if ! command -v python3 >/dev/null 2>&1; then
    fail "python3 not found. Install Python 3.10 or newer first."
fi

PY_VER="$(python3 -c 'import sys; print("{}.{}".format(*sys.version_info[:2]))')"
PY_MAJOR="${PY_VER%%.*}"
PY_MINOR="${PY_VER##*.}"

if [ "${PY_MAJOR}" -lt 3 ] || { [ "${PY_MAJOR}" -eq 3 ] && [ "${PY_MINOR}" -lt 10 ]; }; then
    fail "Python ${PY_VER} found. Project FORGE requires Python 3.10 or newer."
fi
ok "Python ${PY_VER}"

# ---------------------------------------------------------------------------
# Step 2: pip available, optionally upgrade
# ---------------------------------------------------------------------------

section "pip check"

if ! python3 -m pip --version >/dev/null 2>&1; then
    fail "pip is not available for python3. Install it with: sudo apt install python3-pip"
fi

PIP_VER="$(python3 -m pip --version | awk '{print $2}')"
PIP_MAJOR="${PIP_VER%%.*}"
ok "pip ${PIP_VER}"

if [ "${PIP_MAJOR}" -lt 23 ]; then
    printf "${C_DIM}pip is older than 23.x. Upgrade to latest? [Y/n]${C_END} "
    read -r ans
    case "${ans}" in
        n|N|no|No) warn "Skipping pip upgrade.";;
        *) python3 -m pip install --user --upgrade pip || warn "pip upgrade failed; continuing.";;
    esac
fi

# ---------------------------------------------------------------------------
# Step 3: PyTorch with CUDA 12.8 wheel (Blackwell support), with fallback
# ---------------------------------------------------------------------------

section "PyTorch (CUDA 12.8 / cu128)"

CU128_INDEX="https://download.pytorch.org/whl/cu128"
if python3 -m pip install --user --index-url "${CU128_INDEX}" torch torchvision; then
    ok "Installed torch + torchvision from ${CU128_INDEX}"
else
    warn "cu128 wheel install failed. Falling back to default PyPI wheel."
    if ! python3 -m pip install --user torch torchvision; then
        fail "PyTorch install failed."
    fi
    ok "Installed torch + torchvision from default index"
fi

# ---------------------------------------------------------------------------
# Step 4: Remaining dependencies
# ---------------------------------------------------------------------------

section "Remaining Python dependencies"

DEPS=(numpy matplotlib customtkinter pandas scipy Pillow)
if ! python3 -m pip install --user "${DEPS[@]}"; then
    fail "Dependency install failed."
fi
ok "Installed: ${DEPS[*]}"

# ---------------------------------------------------------------------------
# Step 5: CUDA verification (warn only)
# ---------------------------------------------------------------------------

section "CUDA verification"

CUDA_OUT="$(python3 -c 'import torch; print(torch.cuda.is_available()); print(torch.version.cuda or "n/a"); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a")' 2>&1)" || CUDA_OUT="error"
CUDA_AVAIL="$(printf '%s\n' "${CUDA_OUT}" | sed -n '1p')"
CUDA_VER="$(printf '%s\n' "${CUDA_OUT}" | sed -n '2p')"
CUDA_DEV="$(printf '%s\n' "${CUDA_OUT}" | sed -n '3p')"

if [ "${CUDA_AVAIL}" = "True" ]; then
    ok "CUDA available — ${CUDA_VER} on ${CUDA_DEV}"
else
    warn "CUDA not available. CPU-only installs work for inspection / play,"
    warn "but training will be unusably slow. If you have an NVIDIA GPU,"
    warn "verify the NVIDIA driver and CUDA runtime, then re-run this script."
fi

# ---------------------------------------------------------------------------
# Step 6 + 7: Icon + .desktop install
# ---------------------------------------------------------------------------

section "Desktop integration"

if [ ! -f "${ICON_SRC}" ]; then
    warn "Icon not found at ${ICON_SRC}; skipping icon install."
else
    mkdir -p "${ICON_DST_DIR}"
    cp "${ICON_SRC}" "${ICON_DST}" || fail "Failed to copy icon to ${ICON_DST}"
    ok "Icon installed: ${ICON_DST}"
fi

mkdir -p "${DESKTOP_DST_DIR}"

if [ ! -f "${DESKTOP_SRC}" ]; then
    fail "ProjectFORGE.desktop not found at ${DESKTOP_SRC}"
fi

# Substitute absolute paths into the .desktop file at install time so the
# launcher works regardless of where the user cloned the repo.
sed \
    -e "s|@PROJECT_ROOT@|${PROJECT_ROOT}|g" \
    -e "s|@ICON_PATH@|${ICON_DST}|g" \
    "${DESKTOP_SRC}" > "${DESKTOP_DST}" || fail "Failed to install ${DESKTOP_DST}"

chmod 644 "${DESKTOP_DST}"
ok ".desktop installed: ${DESKTOP_DST}"

# ---------------------------------------------------------------------------
# Step 8: Refresh desktop database
# ---------------------------------------------------------------------------

section "Refresh application database"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${DESKTOP_DST_DIR}" >/dev/null 2>&1 \
        && ok "Desktop database refreshed" \
        || warn "update-desktop-database returned non-zero (non-fatal)"
else
    warn "update-desktop-database not installed; launcher may need a re-login to appear."
fi

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------

section "Done"
cat <<EOF
${C_OK}Project FORGE is installed.${C_END}

Launch the GUI:
    Activities menu  ->  "Project FORGE"
  or
    python3 ${PROJECT_ROOT}/scripts/launch_gui.py

Train from the CLI (recommended for overnight runs):
    python3 ${PROJECT_ROOT}/scripts/train.py --help
    python3 ${PROJECT_ROOT}/scripts/train.py \\
        --iterations 100 --games-per-iter 75 --simulations 300 \\
        --batch-size 256 --buffer-size 100000

EOF

exit 0
