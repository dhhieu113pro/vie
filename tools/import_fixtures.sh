#!/data/data/com.termux/files/usr/bin/bash
# Verify + unpack the Colab fixture ZIP (docs/plan Task 4/7).
# Usage: import_fixtures.sh [fixtures.zip]   (default: ~/storage/downloads/fixtures.zip)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ZIP="${1:-$HOME/storage/downloads/fixtures.zip}"
DEST="$ROOT/crates/vie-vieneu-turbo/tests"
TMP="$(mktemp -d /data/data/com.termux/files/usr/tmp/opencode/fixtures.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

[ -f "$ZIP" ] || { echo "fixture ZIP not found: $ZIP (pass a path or save fixtures.zip to Downloads)" >&2; exit 1; }
command -v unzip >/dev/null || { echo "unzip not installed: pkg install unzip" >&2; exit 1; }

unzip -q -o "$ZIP" -d "$TMP"

# The notebook writes fixtures.sha256 (archive root or inside fixtures/).
MANIFEST="$TMP/fixtures.sha256"
if [ ! -f "$MANIFEST" ] && [ -f "$TMP/fixtures/fixtures.sha256" ]; then
	MANIFEST="$TMP/fixtures/fixtures.sha256"
fi
[ -f "$MANIFEST" ] || { echo "ZIP has no fixtures.sha256 — corrupt transfer" >&2; exit 1; }

# Normalize to manifest-relative dir, then verify every entry.
MDIR="$(dirname "$MANIFEST")"
(cd "$MDIR" && sha256sum -c "$MANIFEST") || { echo "sha256 mismatch — corrupted orpartial download" >&2; exit 1; }

[ -d "$MDIR/fixtures" ] || { echo "ZIP has no fixtures/ directory" >&2; exit 1; }

mkdir -p "$DEST"
rm -rf "$DEST/fixtures"
mv "$MDIR/fixtures" "$DEST/fixtures"
cp "$MANIFEST" "$DEST/fixtures.sha256"

for i in 01 02 03 04 05 06; do
	D="$DEST/fixtures/battery-$i"
	[ -f "$D/text.txt" ] || { echo "missing $D/text.txt" >&2; exit 1; }
	[ -f "$D/out.wav" ] || {
		# text artifacts are the gate; a missing wav means partial export
		[ -f "$D/phonemes.txt" ] || { echo "missing $D/phonemes.txt and $D/out.wav" >&2; exit 1; }
		echo "warning: battery-$i has text artifacts but no out.wav (re-download if you need audio)" >&2
	}
done
[ -f "$DEST/fixtures/battery-01/out.wav" ] || { echo "battery-01.wav missing — audio gate needs it" >&2; exit 1; }

# Phase-2 enroll batteries: all seven boundary artifacts per dir must land.
for i in 01 02; do
	D="$DEST/fixtures/enroll-$i"
	for f in denoised.wav fbank.npy fbank_norm.npy speaker_emb.txt ref_codes.txt synth_codes.txt synth_out.wav meta.json; do
		[ -f "$D/$f" ] || { echo "missing $D/$f" >&2; exit 1; }
	done
done

echo "imported: $DEST/fixtures (battery-01..06 + enroll-01/02, battery-01.wav present)"
