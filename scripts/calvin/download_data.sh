#!/usr/bin/env bash
# Download a CALVIN split into data/calvin/ using CALVIN's own download script.
#   debug  ~1.3 GB  (calvin_debug_dataset; a few segments, for smoke tests)
#   D      ~166 GB  (task_D_D)
#   ABC    ~517 GB  (task_ABC_D; the standard zero-shot generalisation benchmark)
#   ABCD   ~656 GB  (task_ABCD_D)
set -euo pipefail
split="${1:?usage: $0 debug|D|ABC|ABCD}"
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$repo_root/data/calvin"
cd "$repo_root/data/calvin"
bash "$repo_root/external/calvin/dataset/download_data.sh" "$split"
rm -f ./*.zip
