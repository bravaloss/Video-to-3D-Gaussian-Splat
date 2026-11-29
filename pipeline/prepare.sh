#!/usr/bin/env bash
# Video (or folder of images) -> COLMAP poses -> undistorted dataset ready for
# Gaussian Splatting training (nerfstudio splatfacto, gsplat, original 3DGS, Brush).
#
# Usage:
#   pipeline/prepare.sh <video_file | image_dir> <output_dir> [options]
#
# Options:
#   --fps N          frames per second to extract from video (default 2)
#   --max-size N     longest image side in pixels (default 1600)
#   --every N        when input is an image dir, keep every Nth image (default 1)
#   --matcher M      sequential | exhaustive (default: sequential for video, exhaustive for images)
#   --gpu 0|1        use GPU for SIFT (default: 0 on macOS, 1 elsewhere)
#
# Output layout (what trainers expect):
#   <output_dir>/images/        undistorted images
#   <output_dir>/sparse/0/      cameras.bin images.bin points3D.bin (PINHOLE cameras)
#   <output_dir>/work/          intermediate files (frames, database, distorted model)
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }
log() { echo -e "\n\033[1;36m==> $*\033[0m"; }

[[ $# -ge 2 ]] || { sed -n '2,20p' "$0"; exit 1; }
INPUT="$1"; OUT="$2"; shift 2

FPS=2; MAX_SIZE=1600; EVERY=1; MATCHER=""
if [[ "$(uname)" == "Darwin" ]]; then GPU=0; else GPU=1; fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fps) FPS="$2"; shift 2 ;;
    --max-size) MAX_SIZE="$2"; shift 2 ;;
    --every) EVERY="$2"; shift 2 ;;
    --matcher) MATCHER="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    *) die "unknown option $1" ;;
  esac
done

command -v colmap >/dev/null || die "colmap not found (brew install colmap)"
[[ -e "$INPUT" ]] || die "input not found: $INPUT"

WORK="$OUT/work"
FRAMES="$WORK/input"
DB="$WORK/database.db"
DISTORTED="$WORK/distorted"
rm -rf "$WORK" "$OUT/images" "$OUT/sparse"
mkdir -p "$FRAMES" "$DISTORTED"

# ---------------------------------------------------------------- 1. frames
# Scale so the longest side is at most MAX_SIZE (works for portrait and landscape).
SCALE="scale='if(gt(iw,ih),min($MAX_SIZE,iw),-2)':'if(gt(iw,ih),-2,min($MAX_SIZE,ih))'"
if [[ -d "$INPUT" ]]; then
  log "Collecting images from $INPUT (every $EVERY)"
  i=0; n=0
  while IFS= read -r f; do
    if (( i % EVERY == 0 )); then
      ffmpeg -loglevel error -y -i "$f" -vf "$SCALE" -q:v 2 "$FRAMES/$(printf '%05d' $n).jpg"
      n=$((n + 1))
    fi
    i=$((i + 1))
  done < <(find "$INPUT" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort)
  : "${MATCHER:=exhaustive}"
else
  command -v ffmpeg >/dev/null || die "ffmpeg not found (brew install ffmpeg)"
  log "Extracting frames at $FPS fps from $INPUT"
  ffmpeg -loglevel error -y -i "$INPUT" -vf "fps=$FPS,$SCALE" -q:v 2 "$FRAMES/%05d.jpg"
  : "${MATCHER:=sequential}"
fi
NUM=$(find "$FRAMES" -name '*.jpg' | wc -l | tr -d ' ')
echo "$NUM frames"
(( NUM >= 10 )) || die "need at least ~10 frames, got $NUM"
(( NUM <= 400 )) || echo "warning: $NUM frames is a lot; consider lowering --fps (COLMAP gets slow)"

# ---------------------------------------------------------------- 2. features
log "Extracting SIFT features (gpu=$GPU)"
colmap feature_extractor \
  --database_path "$DB" \
  --image_path "$FRAMES" \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model OPENCV \
  --FeatureExtraction.use_gpu "$GPU"

# ---------------------------------------------------------------- 3. matching
log "Matching features ($MATCHER)"
case "$MATCHER" in
  sequential) colmap sequential_matcher --database_path "$DB" --FeatureMatching.use_gpu "$GPU" --SequentialMatching.overlap 15 ;;
  exhaustive) colmap exhaustive_matcher --database_path "$DB" --FeatureMatching.use_gpu "$GPU" ;;
  *) die "unknown matcher $MATCHER" ;;
esac

# ---------------------------------------------------------------- 4. SfM
log "Running sparse reconstruction (mapper)"
mkdir -p "$DISTORTED/sparse"
colmap mapper \
  --database_path "$DB" \
  --image_path "$FRAMES" \
  --output_path "$DISTORTED/sparse" \
  --Mapper.ba_global_function_tolerance 0.000001

# Mapper can produce several disconnected models; keep the one with the most images.
BEST=""; BEST_SIZE=0
for m in "$DISTORTED"/sparse/*/; do
  [[ -f "$m/images.bin" ]] || continue
  s=$(wc -c < "$m/images.bin")
  if (( s > BEST_SIZE )); then BEST_SIZE=$s; BEST="$m"; fi
done
[[ -n "$BEST" ]] || die "COLMAP failed to reconstruct any model. Try more overlap, less blur, or --matcher exhaustive."
MODELS=$(find "$DISTORTED/sparse" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
(( MODELS > 1 )) && echo "note: mapper produced $MODELS models; using largest ($BEST)"

# ---------------------------------------------------------------- 5. undistort
log "Undistorting images to PINHOLE cameras"
colmap image_undistorter \
  --image_path "$FRAMES" \
  --input_path "$BEST" \
  --output_path "$OUT" \
  --output_type COLMAP
mkdir -p "$OUT/sparse/0"
find "$OUT/sparse" -maxdepth 1 -type f -exec mv {} "$OUT/sparse/0/" \;
rm -rf "$OUT/stereo" "$OUT"/run-colmap-*.sh

# ---------------------------------------------------------------- summary
log "Done"
colmap model_analyzer --path "$OUT/sparse/0" 2>&1 | grep -E "Cameras|Images|Registered|Points|Mean reprojection" || true
echo
echo "Dataset: $OUT  (images/ + sparse/0/)"
echo "Registered $(ls "$OUT/images" | wc -l | tr -d ' ') of $NUM frames."
echo "Copy it to your training PC, e.g.:  tar czf dataset.tgz -C \"$OUT\" images sparse"
