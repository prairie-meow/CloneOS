#!/usr/bin/env bash
set -euo pipefail

REPO="prairie-meow/CloneOS"
INSTALL_DIR="${CLONEOS_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}-${ARCH}" in
  Darwin-arm64)  TARGET="aarch64-apple-darwin" ;;
  Darwin-x86_64) TARGET="x86_64-apple-darwin" ;;
  Linux-x86_64)  TARGET="x86_64-unknown-linux-musl" ;;
  Linux-aarch64) TARGET="aarch64-unknown-linux-musl" ;;
  *)
    echo "Unsupported platform: ${OS}-${ARCH}. Build from source via: cargo install --git https://github.com/${REPO} cloneos-cli" >&2
    exit 1
    ;;
esac

mkdir -p "${INSTALL_DIR}"
echo "Installing cloneos (${TARGET}) to ${INSTALL_DIR}..."
LATEST_URL="https://github.com/${REPO}/releases/latest/download/cloneos-${TARGET}.tar.gz"
curl -fsSL "${LATEST_URL}" | tar -xz -C "${INSTALL_DIR}"
chmod +x "${INSTALL_DIR}/cloneos"
echo "CloneOS installed! Run 'cloneos lsmod' or 'cloneos top --demo' to inspect the kernel."
