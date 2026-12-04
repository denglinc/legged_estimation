#!/usr/bin/env bash
# Builds the documentation site for GitHub Pages: each page from GitHub Markdown with dollar math to HTML by pandoc,
# the math typeset by MathJax in the browser, links between pages rewritten from .md to .html.
# Usage: site/build.sh <output directory>
set -euo pipefail
out=${1:-_site}
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
mkdir -p "$out"
# name|source|title
pages=(
  "index|$here/index.md|legged_estimation: Legged Estimation and Calibration"
  "contact_aided_ekf|$root/docs/contact_aided_ekf.md|Contact-aided (invariant) EKF"
  "contact_aided_mhe|$root/docs/contact_aided_mhe.md|Contact-aided (invariant) MHE"
  "contact|$root/docs/contact.md|Contact: the front end and the slip density"
  "solvers|$root/docs/solvers.md|The window solvers"
  "calibration|$root/docs/calibration.md|Calibration"
  "results_b1|$root/docs/results_b1.md|B1"
  "results_g1|$root/docs/results_g1.md|G1"
  "results_calibration|$root/docs/results_calibration.md|Calibration results"
)
# the pages' figures, beside them as the pages link them (figures/<page>/...)
if [ -d "$root/docs/figures" ]; then
  rm -rf "$out/figures"
  cp -r "$root/docs/figures" "$out/figures"
fi
for entry in "${pages[@]}"; do
  IFS='|' read -r name src title <<< "$entry"
  toc=(--toc --toc-depth 3)
  [ "$name" = index ] && toc=()
  pandoc --from gfm+tex_math_dollars --to html5 --standalone --template "$here/template.html" \
    --mathjax="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml-full.js" \
    --lua-filter "$here/links.lua" "${toc[@]}" --metadata pagetitle="$title" --variable "page-$name=true" \
    --output "$out/$name.html" "$src"
done
echo "built ${#pages[@]} pages in $out"
