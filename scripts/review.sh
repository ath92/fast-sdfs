#!/usr/bin/env bash
# Run the full test suite and render a viewable review bundle.
#
#   bash scripts/review.sh
#
# Output defaults to ./review. Override with REVIEW_DIR=/some/path.
# Requires macOS `sips` and a Metal adapter for the GPU tests/renders.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

if [[ -d "$REPO/.cargo-home" && -z "${CARGO_HOME:-}" ]]; then
  export CARGO_HOME="$REPO/.cargo-home"
  export CARGO_NET_OFFLINE=true
fi

if ! command -v sips >/dev/null 2>&1; then
  echo "error: sips is required to convert PPM to PNG" >&2
  exit 1
fi

REVIEW="${REVIEW_DIR:-$REPO/review}"
case "$REVIEW" in
  "$REPO/review" | "$REPO/review/"*) ;;
  *)
    echo "error: refusing to clean REVIEW_DIR=$REVIEW; use $REPO/review or a child of it" >&2
    exit 1
    ;;
esac

rm -rf -- "$REVIEW"
mkdir -p "$REVIEW"/{logs,data,golden/gpu,golden/cpu,golden/dense,golden/brickmap,golden/brickmap_lossy,clipmap,debug,curated,raw/gpu,raw/cpu,raw/debug,raw/dense,raw/brickmap,raw/brickmap_lossy,raw/clipmap}
LOG="$REVIEW/logs"
FAIL=0

step() {
  local name="$1"
  shift
  echo "== $name =="
  if "$@" >"$LOG/$name.txt" 2>&1; then
    echo "ok"
  else
    echo "FAILED (see logs/$name.txt)"
    FAIL=1
  fi
}

ppm_to_png() {
  local ppm="$1" png="$2"
  if sips -s format png "$ppm" --out "$png" >/dev/null 2>&1; then
    return 0
  fi
  echo "warning: sips failed for $ppm" >&2
  return 1
}

step tests cargo test --workspace -- --test-threads=1 --nocapture
step baseline cargo run -q -p sdf-gpu --release --example golden_baseline -- check
step performance cargo run -q -p sdf-gpu --release --example golden_perf -- check
step clipmap-holes cargo run -q -p sdf-gpu --release --example clipmap_no_holes -- 160 90
step clipmap-captures env SDF_CLIPMAP_CAPTURE_DIR="$REVIEW/raw/clipmap" \
  cargo run -q -p sdf-gpu --release --example clipmap_measure -- "$REVIEW/data/clipmap_seed0.json"
step clipmap-flythrough env SDF_FLY_WIDTH=640 SDF_FLY_HEIGHT=360 \
  SDF_FLY_CAPTURE="$REVIEW/raw/clipmap/flythrough.ppm" SDF_FLY_CAPTURE_FRAME=600 \
  cargo run -q -p sdf-gpu --release --example clipmap_flythrough -- "$REVIEW/data/clipmap_flythrough.json"
step build-cli cargo build -p sdf-cli --release

BIN="$REPO/target/release/sdf-cli"
if [[ ! -x "$BIN" ]]; then
  echo "error: $BIN was not built" >&2
  exit 1
fi

: >"$LOG/render.txt"
SCENES=$("$BIN" --list-scenes 2>/dev/null | sed -n 's/^golden: //p' | tr ' ' '\n' | sed '/^$/d')
for scene in $SCENES; do
  for backend in gpu cpu; do
    if [[ "$backend" == gpu ]]; then
      width=640
      height=480
    else
      width=320
      height=240
    fi
    ppm="$REVIEW/raw/$backend/$scene.ppm"
    png="$REVIEW/golden/$backend/$scene.png"
    echo "render $backend $scene" >>"$LOG/render.txt"
    if "$BIN" --scene "golden:$scene" --backend "$backend" \
      --width "$width" --height "$height" --out "$ppm" >>"$LOG/render.txt" 2>&1; then
      ppm_to_png "$ppm" "$png" || FAIL=1
    else
      echo "failed: $backend $scene" >>"$LOG/render.txt"
      FAIL=1
    fi
  done

  # Dense v0 golden render, paired with the GPU teacher below.
  dense_grid=256
  ppm="$REVIEW/raw/dense/$scene.ppm"
  png="$REVIEW/golden/dense/$scene.png"
  echo "render dense $scene @ ${dense_grid}^3" >>"$LOG/render.txt"
  if "$BIN" --scene "golden:$scene" --backend dense --grid "$dense_grid" \
    --width 640 --height 480 --out "$ppm" >>"$LOG/render.txt" 2>&1; then
    ppm_to_png "$ppm" "$png" || FAIL=1
    echo "$dense_grid" >"${png%.png}.grid"
  else
    echo "failed: dense $scene" >>"$LOG/render.txt"
    FAIL=1
  fi

  ppm="$REVIEW/raw/brickmap/$scene.ppm"
  png="$REVIEW/golden/brickmap/$scene.png"
  echo "render brickmap $scene" >>"$LOG/render.txt"
  if "$BIN" --scene "golden:$scene" --backend brickmap --bricks 64 \
    --width 640 --height 480 --out "$ppm" >>"$LOG/render.txt" 2>&1; then
    ppm_to_png "$ppm" "$png" || FAIL=1
  else
    echo "failed: brickmap $scene" >>"$LOG/render.txt"
    FAIL=1
  fi

  # Same brickmap and camera, field-only hit path: no exact tape refinement.
  ppm="$REVIEW/raw/brickmap_lossy/$scene.ppm"
  png="$REVIEW/golden/brickmap_lossy/$scene.png"
  echo "render brickmap lossy $scene" >>"$LOG/render.txt"
  if "$BIN" --scene "golden:$scene" --backend brickmap --bricks 64 \
    --brickmap-mode lossy \
    --width 640 --height 480 --out "$ppm" >>"$LOG/render.txt" 2>&1; then
    ppm_to_png "$ppm" "$png" || FAIL=1
  else
    echo "failed: brickmap lossy $scene" >>"$LOG/render.txt"
    FAIL=1
  fi
done

for scene in $SCENES; do
  if [[ ! -f "$REVIEW/golden/gpu/$scene.png" || ! -f "$REVIEW/golden/dense/$scene.png" || ! -f "$REVIEW/golden/brickmap/$scene.png" || ! -f "$REVIEW/golden/brickmap_lossy/$scene.png" ]]; then
    echo "missing pair: $scene" >&2
    FAIL=1
  fi
done

# Clipmap captures: PPM from the measurement example, PNG for the gallery.
for ppm in "$REVIEW"/raw/clipmap/*.ppm; do
  [[ -e "$ppm" ]] || continue
  name="$(basename "$ppm" .ppm)"
  ppm_to_png "$ppm" "$REVIEW/clipmap/$name.png" || FAIL=1
done

# A representative set of teacher debug views.
for view in shaded depth normal steps hit sdf; do
  ppm="$REVIEW/raw/debug/$view.ppm"
  png="$REVIEW/debug/$view.png"
  if "$BIN" --scene golden:repeat_lattice --backend gpu --debug "$view" \
    --width 640 --height 480 --out "$ppm" >>"$LOG/render.txt" 2>&1; then
    ppm_to_png "$ppm" "$png" || FAIL=1
  else
    echo "failed: debug $view" >>"$LOG/render.txt"
    FAIL=1
  fi
done

# Copy the current machine-readable baselines and curated screenshots.
cp harness/baselines/metal_160x120.json "$REVIEW/data/" 2>/dev/null || true
cp harness/perf/metal_1280x720.json "$REVIEW/data/" 2>/dev/null || true
cp harness/perf/dense_v0.json "$REVIEW/data/" 2>/dev/null || true
cp "$REPO"/artifacts/*.png "$REVIEW/curated/" 2>/dev/null || true

pair_gallery() {
  echo "<h2>Golden scenes — teacher vs dense</h2>"
  echo "<p>Each pair uses the same camera and a dense 256³ grid.</p>"
  echo "<div class=\"pairs\">"
  for teacher in "$REVIEW/golden/gpu"/*.png; do
    [[ -e "$teacher" ]] || continue
    local scene
    scene="$(basename "$teacher" .png)"
    local dense="$REVIEW/golden/dense/$scene.png"
    [[ -e "$dense" ]] || continue
    local grid
    grid="$(cat "${dense%.png}.grid" 2>/dev/null || echo "?")"
    local teacher_rel="${teacher#"$REVIEW/"}"
    local dense_rel="${dense#"$REVIEW/"}"
    echo "<div class=\"pair\">"
    echo "<div class=\"pair-title\">$scene</div>"
    echo "<div class=\"pair-row\">"
    echo "<figure><a href=\"$teacher_rel\"><img src=\"$teacher_rel\" loading=\"lazy\"></a><figcaption>teacher</figcaption></figure>"
    echo "<figure><a href=\"$dense_rel\"><img src=\"$dense_rel\" loading=\"lazy\"></a><figcaption>dense ${grid}³</figcaption></figure>"
    echo "</div>"
    echo "</div>"
  done
  echo "</div>"
}

brickmap_pair_gallery() {
  echo "<h2>Golden scenes — teacher vs brickmap</h2>"
  echo "<p>Brickmap: 64³ top-level bricks = 448³ effective cells, 8³ samples per brick.</p>"
  echo "<div class=\"pairs\">"
  for teacher in "$REVIEW/golden/gpu"/*.png; do
    [[ -e "$teacher" ]] || continue
    local scene
    scene="$(basename "$teacher" .png)"
    local brickmap="$REVIEW/golden/brickmap/$scene.png"
    [[ -e "$brickmap" ]] || continue
    local teacher_rel="${teacher#"$REVIEW/"}"
    local brickmap_rel="${brickmap#"$REVIEW/"}"
    echo "<div class=\"pair\">"
    echo "<div class=\"pair-title\">$scene</div>"
    echo "<div class=\"pair-row\">"
    echo "<figure><a href=\"$teacher_rel\"><img src=\"$teacher_rel\" loading=\"lazy\"></a><figcaption>teacher</figcaption></figure>"
    echo "<figure><a href=\"$brickmap_rel\"><img src=\"$brickmap_rel\" loading=\"lazy\"></a><figcaption>brickmap</figcaption></figure>"
    echo "</div>"
    echo "</div>"
  done
  echo "</div>"
}

brickmap_lossy_pair_gallery() {
  echo "<h2>Golden scenes — brickmap exact vs lossy (field only)</h2>"
  echo "<p>Same baked brickmap and camera; lossy shades the interpolated R8 field with no exact-tape refine.</p>"
  echo "<div class=\"pairs\">"
  for exact in "$REVIEW/golden/brickmap"/*.png; do
    [[ -e "$exact" ]] || continue
    local scene
    scene="$(basename "$exact" .png)"
    local lossy="$REVIEW/golden/brickmap_lossy/$scene.png"
    [[ -e "$lossy" ]] || continue
    local exact_rel="${exact#"$REVIEW/"}"
    local lossy_rel="${lossy#"$REVIEW/"}"
    echo "<div class=\"pair\">"
    echo "<div class=\"pair-title\">$scene</div>"
    echo "<div class=\"pair-row\">"
    echo "<figure><a href=\"$exact_rel\"><img src=\"$exact_rel\" loading=\"lazy\"></a><figcaption>brickmap exact</figcaption></figure>"
    echo "<figure><a href=\"$lossy_rel\"><img src=\"$lossy_rel\" loading=\"lazy\"></a><figcaption>brickmap lossy</figcaption></figure>"
    echo "</div>"
    echo "</div>"
  done
  echo "</div>"
}

gallery() {
  local title="$1" dir="$2"
  local count=0
  echo "<h2>$title</h2><div class=\"grid\">"
  for file in "$dir"/*.png; do
    [[ -e "$file" ]] || continue
    local rel="${file#"$REVIEW/"}"
    local name
    name="$(basename "$file" .png)"
    echo "<figure><a href=\"$rel\"><img src=\"$rel\" loading=\"lazy\"></a><figcaption>$name</figcaption></figure>"
    count=$((count + 1))
  done
  if [[ $count -eq 0 ]]; then
    echo "<p>No images.</p>"
  fi
  echo "</div>"
}

{
  cat <<'HTML'
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SDF review bundle</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; padding: 24px; background: #14161a; color: #e8e8ee;
         font: 14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  h1 { margin-top: 0; }
  h2 { margin-top: 32px; border-bottom: 1px solid #333; padding-bottom: 6px; }
  a { color: #8ab4ff; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px; }
  .pairs { display: grid; grid-template-columns: repeat(auto-fill, minmax(540px, 1fr)); gap: 20px; }
  .pair { background: #1c1f24; border: 1px solid #2b2f36; border-radius: 8px; padding: 10px; }
  .pair-title { font-weight: 600; margin: 2px 0 8px; }
  .pair-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  @media (max-width: 620px) { .pairs { grid-template-columns: 1fr; } .pair-row { grid-template-columns: 1fr; } }
  figure { margin: 0; background: #1c1f24; border: 1px solid #2b2f36; border-radius: 8px; overflow: hidden; }
  figure img { display: block; width: 100%; height: auto; background: #0c0d10; }
  figcaption { padding: 8px 10px; font-size: 12px; color: #b8bcc6; }
  .links { display: flex; gap: 16px; flex-wrap: wrap; }
</style>
</head>
<body>
<h1>SDF review bundle</h1>
<p>Generated by <code>scripts/review.sh</code>.</p>
<div class="links">
HTML
  echo "<a href=\"logs/tests.txt\">tests log</a>"
  echo "<a href=\"logs/baseline.txt\">correctness baseline log</a>"
  echo "<a href=\"logs/performance.txt\">performance baseline log</a>"
  echo "<a href=\"logs/render.txt\">render log</a>"
  if [[ $FAIL -ne 0 ]]; then
    echo "<strong style=\"color:#ff7b72\">Some steps failed; inspect the logs.</strong>"
  else
    echo "<strong style=\"color:#7ee787\">All steps passed.</strong>"
  fi
  echo "</div>"
  pair_gallery
  brickmap_pair_gallery
  brickmap_lossy_pair_gallery
  gallery "Golden scenes — GPU teacher" "$REVIEW/golden/gpu"
  gallery "Golden scenes — CPU reference" "$REVIEW/golden/cpu"
  gallery "Golden scenes — brickmap exact" "$REVIEW/golden/brickmap"
  gallery "Golden scenes — brickmap lossy" "$REVIEW/golden/brickmap_lossy"
  gallery "Clipmap — large world (2 km, 16 m base)" "$REVIEW/clipmap"
  gallery "Debug views — repeat_lattice" "$REVIEW/debug"
  gallery "Curated documentation images" "$REVIEW/curated"
  cat <<'HTML'
</body>
</html>
HTML
} >"$REVIEW/index.html"

image_count=$(find "$REVIEW" -type f -name '*.png' | wc -l | tr -d ' ')
echo
echo "review bundle: $REVIEW"
echo "png images:    $image_count"
echo "open:          $REVIEW/index.html"
if [[ $FAIL -ne 0 ]]; then
  echo "result:        FAILED — see $LOG"
else
  echo "result:        OK"
fi

if command -v open >/dev/null 2>&1; then
  open "$REVIEW/index.html" >/dev/null 2>&1 || true
fi

exit "$FAIL"
