#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATASET_DIR="${DATASET_DIR:-$ROOT_DIR/datasets/CPSea}"
CPSEA_DIR="$DATASET_DIR/CPSea"
PROPERTIES_DIR="$CPSEA_DIR/CPSea_properties"
PDB_DIR="$CPSEA_DIR/CPSea_pdb"
CACHE_DIR="${CACHE_DIR:-$DATASET_DIR/.download_cache}"
DOWNLOAD_JOBS="${DOWNLOAD_JOBS:-3}"
KAGGLE_VERSION="${KAGGLE_VERSION:-28}"
EXPECTED_DISULFIDE_COUNT=309967
EXPECTED_BASIC_SIZE=330790144
BASE_URL="https://api-kaggle-com.translate.goog/v1/datasets/download/ziyiyang180104/cpsea"
TRANSLATE_QUERY="datasetVersionNumber=${KAGGLE_VERSION}&_x_tr_sl=auto&_x_tr_tl=en&_x_tr_hl=en"

mkdir -p "$PROPERTIES_DIR" "$PDB_DIR" "$CACHE_DIR"

download_file() {
  local remote_name="$1"
  local output_path="$2"
  local expected_size="$3"
  local encoded_name
  local current_size=0
  encoded_name="${remote_name//\//%2F}"

  if [[ -f "$output_path" ]]; then
    current_size="$(stat -c %s "$output_path")"
    if [[ "$current_size" == "$expected_size" ]]; then
      echo "[ready] $output_path ($current_size bytes)"
      return 0
    fi
  fi

  if [[ -f "$output_path.part" ]]; then
    current_size="$(stat -c %s "$output_path.part")"
    if (( current_size > expected_size )); then
      echo "Partial file is larger than expected: $output_path.part" >&2
      return 1
    fi
  fi

  echo "[download] $remote_name -> $output_path"
  curl -fL \
    --retry 12 \
    --retry-delay 5 \
    --retry-all-errors \
    --continue-at - \
    --output "$output_path.part" \
    "$BASE_URL/$encoded_name?$TRANSLATE_QUERY"

  current_size="$(stat -c %s "$output_path.part")"
  if [[ "$current_size" != "$expected_size" ]]; then
    echo "Size mismatch for $remote_name: got $current_size, expected $expected_size" >&2
    return 1
  fi
  mv "$output_path.part" "$output_path"
  echo "[complete] $output_path ($current_size bytes)"
}

export -f download_file
export BASE_URL TRANSLATE_QUERY

BASIC_TSV="$PROPERTIES_DIR/CPSea_Basic.tsv"
download_file \
  "CPSea/CPSea/CPSea_properties/CPSea_Basic.tsv" \
  "$BASIC_TSV" \
  "$EXPECTED_BASIC_SIZE"

FULL_INDEX="$CPSEA_DIR/CPSea_index.txt"
DISULFIDE_INDEX="$CPSEA_DIR/CPSea_disulfide_index.txt"
awk -F '\t' 'NR > 1 {gsub(/\r$/, "", $12); print $1}' \
  "$BASIC_TSV" > "$FULL_INDEX.tmp"
awk -F '\t' 'NR > 1 {gsub(/\r$/, "", $12); if ($12 == "DISULFIDE") print $1}' \
  "$BASIC_TSV" > "$DISULFIDE_INDEX.tmp"
mv "$FULL_INDEX.tmp" "$FULL_INDEX"
mv "$DISULFIDE_INDEX.tmp" "$DISULFIDE_INDEX"

actual_count="$(wc -l < "$DISULFIDE_INDEX")"
if [[ "$actual_count" != "$EXPECTED_DISULFIDE_COUNT" ]]; then
  echo "DISULFIDE count mismatch: got $actual_count, expected $EXPECTED_DISULFIDE_COUNT" >&2
  exit 1
fi
echo "[metadata] selected $actual_count official DISULFIDE entries"

download_chunk() {
  local chunk_number="$1"
  local expected_size=5368709120
  if [[ "$chunk_number" == "17" ]]; then
    expected_size=3119134720
  fi
  download_file \
    "CPSea/CPSea/CPSea_pdb/CPSea_pdb.tar.$chunk_number" \
    "$CACHE_DIR/CPSea_pdb.tar.$chunk_number" \
    "$expected_size"
}
export -f download_chunk
export CACHE_DIR

printf '%02d\n' {0..17} | xargs -P "$DOWNLOAD_JOBS" -I '{}' bash -c 'download_chunk "$1"' _ '{}'

MEMBER_LIST="$CPSEA_DIR/CPSea_disulfide_tar_members.txt"
sed -e 's#^#CPSea_pdb/#' -e 's#$#.pdb.gz#' "$DISULFIDE_INDEX" > "$MEMBER_LIST"

chunks=()
for chunk_number in $(printf '%02d\n' {0..17}); do
  chunks+=("$CACHE_DIR/CPSea_pdb.tar.$chunk_number")
done

echo "[extract] extracting selected structures into $PDB_DIR"
cat "${chunks[@]}" | tar -xf - -C "$CPSEA_DIR" -T "$MEMBER_LIST"

ACTUAL_INDEX="$CPSEA_DIR/CPSea_disulfide_downloaded_index.txt"
MISSING_INDEX="$CPSEA_DIR/CPSea_disulfide_missing_index.txt"
find "$PDB_DIR" -maxdepth 1 -type f -name '*.pdb.gz' -printf '%f\n' \
  | sed 's/\.pdb\.gz$//' | LC_ALL=C sort > "$ACTUAL_INDEX.tmp"
LC_ALL=C sort "$DISULFIDE_INDEX" > "$DISULFIDE_INDEX.sorted.tmp"
comm -23 "$DISULFIDE_INDEX.sorted.tmp" "$ACTUAL_INDEX.tmp" > "$MISSING_INDEX"
mv "$ACTUAL_INDEX.tmp" "$ACTUAL_INDEX"
rm -f "$DISULFIDE_INDEX.sorted.tmp"

missing_count="$(wc -l < "$MISSING_INDEX")"
downloaded_count="$(wc -l < "$ACTUAL_INDEX")"
if [[ "$missing_count" != 0 ]]; then
  echo "Extraction incomplete: $missing_count requested structures are missing" >&2
  exit 1
fi

touch "$CPSEA_DIR/.disulfide_download_complete"
echo "[complete] verified all $EXPECTED_DISULFIDE_COUNT requested structures ($downloaded_count total files in $PDB_DIR)"

