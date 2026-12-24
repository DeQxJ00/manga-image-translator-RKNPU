#!/usr/bin/env bash
# Back up gallery images together with their comparison data, excluding logs.
set -euo pipefail
umask 077
dest=${1:?Specify a new directory outside the repository}
mkdir -- "$dest"
manifest() {
  docker exec manga-rknpu sh -ec '
    cd /app/result
    for f in */final.png */original.png */report.json; do
      if [ -f "$f" ]; then sha256sum "$f"; fi
    done'
}
manifest > "$dest/checksums"
if [[ -s $dest/checksums ]]; then
  cut -c67- "$dest/checksums" | docker exec -i manga-rknpu tar -C /app/result -cf - -T - | tar -C "$dest" -xf -
  (cd "$dest"; sha256sum -c checksums)
fi
manifest | cmp - "$dest/checksums"
echo "Verified gallery backup: $dest"
