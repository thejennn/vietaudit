#!/usr/bin/env bash
# Dựng thư mục build Docker cho prototype trên minipc.
#
# Gồm: code đã commit (git archive HEAD) + dữ liệu tổng hợp (bench, bench_v2, WWI) + kết quả
# benchmark đã đo mà app hiển thị + vie.traineddata. KHÔNG chép data/real, data/raw hay file
# văn phòng ở gốc repo. Danh sách file cố định: thêm dữ liệu mới thì sửa script này.
#
# Dùng (Git Bash, từ gốc repo):
#   bash deploy/minipc/stage.sh /đường/dẫn/thư-mục-mới
#   tar -cf - -C /đường/dẫn/thư-mục-mới . | ssh minipc 'mkdir -p ~/revenue-audit-prototype.new && tar -xf - -C ~/revenue-audit-prototype.new'
# rồi trên minipc thay thư mục cũ và chạy: docker compose up -d --build
set -euo pipefail

OUT=${1:?cần thư mục đích (phải trống hoặc chưa tồn tại)}
ROOT=$(git rev-parse --show-toplevel)
TESSDATA=${TESSDATA:-$HOME/.venvs/revenue-audit/tessdata/vie.traineddata}
PY=${PYTHON:-python}

if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then
  echo "$OUT không trống" >&2; exit 1
fi
mkdir -p "$OUT/data/processed" "$OUT/tessdata"

git -C "$ROOT" archive HEAD | tar -x -C "$OUT"
cp -r "$ROOT/data/bench" "$ROOT/data/bench_v2" "$ROOT/data/wwi" "$OUT/data/"
cp -r "$ROOT/data/processed/bench" "$ROOT/data/processed/wwi" "$OUT/data/processed/"
# Kết quả QAOA dùng trong báo cáo Phase 5 (không chép sampling_qaoa_aer_n8-16.csv: cấu hình cũ).
for f in sampling_qaoa_all_penalty1 sampling_qaoa_top300_penalty1 sampling_qaoa_top300_penalty2; do
  cp "$ROOT/data/processed/$f.csv" "$ROOT/data/processed/$f.config.json" "$OUT/data/processed/"
done
cp "$ROOT/data/processed/e2e_tradeoff.summary.json" "$OUT/data/processed/"
cp "$TESSDATA" "$OUT/tessdata/vie.traineddata"
cp "$ROOT/deploy/minipc/Dockerfile" "$ROOT/deploy/minipc/docker-compose.yml" "$OUT/"

# Manifest của bench ghi tên doanh nghiệp làm nguồn hiệu chỉnh: ẩn tên trước khi đưa lên server.
"$PY" - "$OUT/data/bench/manifest.json" <<'EOF'
import json, sys
path = sys.argv[1]
m = json.load(open(path, encoding="utf-8"))
cal = m.get("calibration", {})
if "source" in cal:
    cal["source"] = "Một doanh nghiệp thật (ẩn danh), tổng hợp từ bảng kê hóa đơn bán ra (không chứa dòng dữ liệu)"
json.dump(m, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
EOF

du -sh "$OUT"
