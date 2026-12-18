#!/usr/bin/env bash
# Optional compatible C++ runtime for older distributions. No system changes.
set -euo pipefail
prefix=${1:-"$HOME/.local/share/hyper-rl-gate-cxx"}
mkdir -p "$prefix"
package=libstdcxx-15.2.0-h9538471_7
tmp=$(mktemp -d)
trap 'rm -f "$tmp/runtime.conda"; rmdir "$tmp"' EXIT
curl -fL --retry 3 -o "$tmp/runtime.conda" "https://repo.anaconda.com/pkgs/main/linux-aarch64/$package.conda"
echo "13c51fceabb26176b862042f079e74bc6bfc527a658dfd76d184bfb4c0cf5e90  $tmp/runtime.conda" | sha256sum --check
unzip -p "$tmp/runtime.conda" "pkg-$package.tar.zst" | tar --zstd -x -C "$prefix"
