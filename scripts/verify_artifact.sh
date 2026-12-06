#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -s checksums/SHA256SUMS
sha256sum --quiet -c checksums/SHA256SUMS
echo "Verified $(wc -l < checksums/SHA256SUMS) files."
