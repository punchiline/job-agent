#!/usr/bin/env bash
# 一键保存并推送到 GitHub（在 Git Bash 里运行：./save.sh "这次改了什么"）
set -e

if [ -z "$1" ]; then
  echo '用法：./save.sh "这次改了什么"'
  echo '例如：./save.sh "优化简历诊断提示词"'
  exit 1
fi

cd "$(dirname "$0")"
git add -A

if git diff --cached --quiet; then
  echo "没有检测到文件改动，无需提交，检查是否需要推送..."
else
  git commit -m "$1"
fi

# 显式调用系统完整版 Git 推送，避免精简版 Git 找不到凭据助手
SYSGIT="/c/Program Files/Git/cmd/git.exe"
if [ -x "$SYSGIT" ]; then
  "$SYSGIT" push
else
  git push
fi
echo "已保存并同步到 GitHub！"
