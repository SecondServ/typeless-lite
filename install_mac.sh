#!/bin/bash
# Lite Typeless — Mac 一键安装 / 更新
# 在终端里运行：
#   curl -fsSL https://raw.githubusercontent.com/SecondServ/typeless-lite/main/install_mac.sh | bash
#
# 它会：按你的芯片（M 系列或 Intel）下载最新版 → 装进“应用程序” → 打开程序和权限设置页。
# 设置、API key、词典都在 ~/Library/Application Support/LiteTypeless/，更新不会动它们。
set -euo pipefail

REPO="SecondServ/typeless-lite"
APP="LiteTypeless.app"
BUNDLE_ID="com.litetypeless.app"

case "$(uname -m)" in
  arm64) ARCH=arm64; CHIP="Apple 芯片（M 系列）" ;;
  x86_64)
    # Intel 版终端也可能跑在 Apple 芯片上（Rosetta），以硬件为准
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ]; then ARCH=arm64; CHIP="Apple 芯片（M 系列）"
    else ARCH=intel; CHIP="Intel 芯片"; fi ;;
  *) echo "不支持的芯片：$(uname -m)"; exit 1 ;;
esac
URL="https://github.com/$REPO/releases/download/latest/LiteTypeless-mac-$ARCH.zip"

DEST=/Applications
[ -w "$DEST" ] || { DEST="$HOME/Applications"; mkdir -p "$DEST"; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "▶ 检测到 $CHIP，下载最新版…"
curl -fL --progress-bar "$URL" -o "$TMP/app.zip"
ditto -x -k "$TMP/app.zip" "$TMP"

echo "▶ 安装到 $DEST …"
pkill -f "$APP/Contents/MacOS/LiteTypeless" 2>/dev/null && sleep 1 || true
rm -rf "$DEST/$APP"
ditto "$TMP/$APP" "$DEST/$APP"
xattr -cr "$DEST/$APP" 2>/dev/null || true

# 每个新版本在 macOS 眼里都是“新程序”，旧的权限记录会让开关看着是开的、其实不生效。
# 这里清掉旧记录，打开程序后重新允许一次即可。
for s in Accessibility ListenEvent PostEvent; do tccutil reset "$s" "$BUNDLE_ID" >/dev/null 2>&1 || true; done

# 别处的旧副本（比如“下载”文件夹里的）会和这份抢权限，提醒一下
OTHERS="$(mdfind "kMDItemCFBundleIdentifier == '$BUNDLE_ID'" 2>/dev/null | grep -v "^$DEST/$APP\$" | grep -v '/.Trash/' || true)"
if [ -n "$OTHERS" ]; then
  echo
  echo "⚠ 发现其他位置还有 LiteTypeless，建议把它们拖进废纸篓（会抢权限）："
  echo "$OTHERS" | sed 's/^/    /'
fi

open "$DEST/$APP"
sleep 2
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"

cat <<EOF

✅ 安装好了。还差最后一步（macOS 规定必须你自己点）：
   1. 第一次打开会让你粘贴 Groq API key（https://console.groq.com/keys 免费申请）
   2. 刚打开的“系统设置 → 隐私与安全性”里，给 LiteTypeless 打开：
        辅助功能、输入监控（麦克风会在第一次录音时弹窗问）
   3. 退出 LiteTypeless 再打开一次
   然后按住 右 Command 说话，松手出字。

以后要更新，再运行一次同一条命令就行。
EOF
