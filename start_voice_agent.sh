#!/usr/bin/env bash
# ============================================================
# start_voice_agent.sh（单脚本版）
# 自动检测/启动所需驱动，打印启动情况；
# 全部必需驱动就绪后才启动 voice_agent_m3pro.py。
#
# 用法：
#   bash start_voice_agent.sh               # 语音模式
#   bash start_voice_agent.sh --text        # 文字模式
#   bash start_voice_agent.sh --text --dry-run   # 不检查驱动，仅测试 Agent
#   bash start_voice_agent.sh --nav         # 同时要求并启动导航
#   bash start_voice_agent.sh --no-camera   # 不要求相机
#
# 除 --nav / --no-camera / --dry-run 外，其余参数原样传给
# voice_agent_m3pro.py。
#
# 可选环境变量：
#   START_AGENT_SH / CAR_BASE_CMD / CAMERA_CMD / NAV_BASE_CMD / NAV_CMD
#   BATTERY_TOPIC / ODOM_TOPIC / CAMERA_TOPIC / NAV_ACTION
#   LOG_DIR, ROS_DOMAIN_ID
# ============================================================

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1

# ------------------------- 配置 -------------------------

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"

START_AGENT_SH="${START_AGENT_SH:-$HOME/start_agent.sh}"
BATTERY_TOPIC="${BATTERY_TOPIC:-/battery}"
ODOM_TOPIC="${ODOM_TOPIC:-/odom}"
CAMERA_TOPIC="${CAMERA_TOPIC:-/camera/color/image_raw}"
NAV_ACTION="${NAV_ACTION:-/navigate_to_pose}"

CAR_BASE_CMD="${CAR_BASE_CMD:-ros2 launch m3pro_bringup car_base.launch.py}"
CAMERA_CMD="${CAMERA_CMD:-ros2 launch orbbec_camera dabai_dcw2.launch.py}"
NAV_BASE_CMD="${NAV_BASE_CMD:-ros2 launch M3Pro_navigation base_bringup.launch.py}"
NAV_CMD="${NAV_CMD:-ros2 launch M3Pro_navigation navigation2.launch.py}"

LOG_DIR="${LOG_DIR:-$HOME/m3pro_logs}"

# 是否要求相机：1=要求，0=不要求
REQUIRE_CAMERA="${REQUIRE_CAMERA:-1}"
# 是否要求导航：1=要求并启动，0=不要求
REQUIRE_NAV="${REQUIRE_NAV:-0}"
# dry-run 时跳过驱动
DRY_RUN=0

PY_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --nav)
      REQUIRE_NAV=1
      ;;
    --no-camera)
      REQUIRE_CAMERA=0
      ;;
    --dry-run)
      DRY_RUN=1
      PY_ARGS+=("$arg")
      ;;
    -h|--help)
      cat <<'EOF'
用法：bash start_voice_agent.sh [选项] [传给 voice_agent_m3pro.py 的参数]

选项：
  --nav          同时要求并启动导航（默认不要求）
  --no-camera    不要求相机
  --dry-run      跳过驱动检查，直接运行 voice_agent_m3pro.py
  -h, --help     显示帮助

示例：
  bash start_voice_agent.sh --text
  bash start_voice_agent.sh --nav
  bash start_voice_agent.sh --text --dry-run
EOF
      exit 0
      ;;
    *)
      PY_ARGS+=("$arg")
      ;;
  esac
done

# ------------------------- 通用函数 -------------------------

log() {
  printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

run_python_agent() {
  # 自动使用脚本同目录下的 Vosk 模型（如果存在）
  if [ -d "$HERE/vosk-model-small-cn-0.22" ]; then
    export VOSK_MODEL_PATH="$HERE/vosk-model-small-cn-0.22"
  elif [ -d "$HOME/Desktop/fph/vosk-model-small-cn-0.22" ]; then
    export VOSK_MODEL_PATH="$HOME/Desktop/fph/vosk-model-small-cn-0.22"
  fi

  if [ -z "${OPENAI_API_KEY:-}${DASHSCOPE_API_KEY:-}${DEEPSEEK_API_KEY:-}" ]; then
    log "[警告] 未检测到 API Key 环境变量，请确认已 source ~/.bashrc 或已 export"
  fi

  log "全部必要驱动已就绪，启动 voice_agent_m3pro.py ${PY_ARGS[*]:-}"
  exec python3 "$HERE/voice_agent_m3pro.py" "${PY_ARGS[@]}"
}

if [ "$DRY_RUN" = 1 ]; then
  log "--dry-run：跳过驱动检查，直接运行 Agent 测试"
  run_python_agent
fi

# ------------------------- 加载 ROS 环境 -------------------------

if [ ! -f /opt/ros/humble/setup.bash ]; then
  log "[错误] 找不到 /opt/ros/humble/setup.bash，请确认已安装 ROS2 Humble"
  exit 1
fi

# shellcheck disable=SC1091
set +u
source /opt/ros/humble/setup.bash

for ws in "$HOME/M3Pro_ws" "$HOME/yahboomcar_ws" "$HOME/m3pro_ws"; do
  if [ -f "$ws/install/setup.bash" ]; then
    # shellcheck disable=SC1090
    source "$ws/install/setup.bash"
  fi
done
set -u

mkdir -p "$LOG_DIR"

topic_exists() {
  timeout 6 ros2 topic list 2>/dev/null | grep -qx -- "$1"
}

action_exists() {
  local name="$1"
  case "$name" in
    /*) ;;
    *) name="/$name" ;;
  esac
  timeout 6 ros2 action list 2>/dev/null | grep -qx -- "$name"
}

pkg_exists() {
  timeout 8 ros2 pkg list 2>/dev/null | grep -qx -- "$1"
}

proc_running() {
  pgrep -f -- "$1" >/dev/null 2>&1
}

wait_topic() {
  local topic="$1"
  local timeout="${2:-30}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout" ]; do
    if topic_exists "$topic"; then
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  return 1
}

wait_action() {
  local action="$1"
  local timeout="${2:-60}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout" ]; do
    if action_exists "$action"; then
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  return 1
}

start_bg() {
  local name="$1"
  local cmd="$2"
  log "启动 [$name]：$cmd"
  nohup bash -c "$cmd" >"$LOG_DIR/$name.log" 2>&1 &
  log "    日志：$LOG_DIR/$name.log  (PID $!)"
}

# 记录各驱动状态
AGENT_OK=0
BASE_OK=0
CAMERA_OK=0
NAV_OK=0

# ------------------------- 1. MicroROS 底盘代理 -------------------------

log "===== 1/4 检查 MicroROS 底盘代理 ====="

if topic_exists "$BATTERY_TOPIC"; then
  log "[OK] 已检测到 $BATTERY_TOPIC"
  AGENT_OK=1
else
  log "[缺失] 未检测到 $BATTERY_TOPIC"

  if proc_running "micro_ros_agent|MicroXRCEAgent"; then
    log "发现 MicroROS Agent 进程，等待 $BATTERY_TOPIC 出现..."
    if wait_topic "$BATTERY_TOPIC" 30; then
      log "[OK] $BATTERY_TOPIC 已出现"
      AGENT_OK=1
    else
      log "[失败] 30 秒内未出现 $BATTERY_TOPIC"
    fi
  else
    if [ ! -f "$START_AGENT_SH" ]; then
      FOUND_AGENT="$(find "$HOME" -maxdepth 3 -name start_agent.sh 2>/dev/null | head -n 1 || true)"
      if [ -n "$FOUND_AGENT" ]; then
        START_AGENT_SH="$FOUND_AGENT"
      fi
    fi

    if [ -f "$START_AGENT_SH" ]; then
      start_bg "micro_ros" "cd '$HOME' && sh '$START_AGENT_SH'"
      if wait_topic "$BATTERY_TOPIC" 30; then
        log "[OK] $BATTERY_TOPIC 已出现"
        AGENT_OK=1
      else
        log "[失败] 30 秒内未出现 $BATTERY_TOPIC"
      fi
    else
      log "[失败] 找不到 start_agent.sh，也检测不到 $BATTERY_TOPIC"
      log "       请检查脚本路径，或设置 START_AGENT_SH 后重试"
    fi
  fi
fi

# ------------------------- 2. 底盘 / 里程计 / TF -------------------------

log "===== 2/4 检查底盘节点 ====="

if topic_exists "$ODOM_TOPIC"; then
  log "[OK] 已检测到 $ODOM_TOPIC"
  BASE_OK=1
else
  log "[缺失] 未检测到 $ODOM_TOPIC"

  if proc_running "car_base.launch.py"; then
    log "发现 car_base.launch.py 进程，等待 $ODOM_TOPIC 出现..."
    if wait_topic "$ODOM_TOPIC" 20; then
      log "[OK] $ODOM_TOPIC 已出现"
      BASE_OK=1
    else
      log "[失败] 20 秒内未出现 $ODOM_TOPIC"
    fi
  elif pkg_exists "m3pro_bringup"; then
    start_bg "car_base" "$CAR_BASE_CMD"
    if wait_topic "$ODOM_TOPIC" 30; then
      log "[OK] $ODOM_TOPIC 已出现"
      BASE_OK=1
    else
      log "[失败] 30 秒内未出现 $ODOM_TOPIC"
    fi
  else
    log "[失败] 未找到 m3pro_bringup 包"
    log "       请先 source 对应工作空间，或用 CAR_BASE_CMD 指定命令"
  fi
fi

# ------------------------- 3. 深度相机 -------------------------

if [ "$REQUIRE_CAMERA" = 1 ]; then
  log "===== 3/4 检查深度相机 ====="

  if topic_exists "$CAMERA_TOPIC"; then
    log "[OK] 已检测到 $CAMERA_TOPIC"
    CAMERA_OK=1
  else
    log "[缺失] 未检测到 $CAMERA_TOPIC"

    if pkg_exists "orbbec_camera"; then
      start_bg "camera" "$CAMERA_CMD"
      if wait_topic "$CAMERA_TOPIC" 25; then
        log "[OK] $CAMERA_TOPIC 已出现"
        CAMERA_OK=1
      else
        log "[失败] 25 秒内未出现 $CAMERA_TOPIC"
      fi
    else
      log "[失败] 未找到 orbbec_camera 包"
      log "       可用 CAMERA_CMD 指定相机启动命令"
    fi
  fi
else
  log "===== 3/4 跳过相机（--no-camera）====="
  CAMERA_OK=1
fi

# ------------------------- 4. 导航 -------------------------

if [ "$REQUIRE_NAV" = 1 ]; then
  log "===== 4/4 检查导航（Nav2）====="

  if action_exists "$NAV_ACTION"; then
    log "[OK] 已检测到 $NAV_ACTION"
    NAV_OK=1
  else
    log "[缺失] 未检测到 $NAV_ACTION"

    if pkg_exists "M3Pro_navigation"; then
      start_bg "nav_base" "$NAV_BASE_CMD"
      sleep 2
      start_bg "nav2" "$NAV_CMD"
      if wait_action "$NAV_ACTION" 60; then
        log "[OK] $NAV_ACTION 已出现"
        NAV_OK=1
      else
        log "[失败] 60 秒内未出现 $NAV_ACTION"
        log "       请确认已加载地图/定位；查看 $LOG_DIR/navigation2.log"
      fi
    else
      log "[失败] 未找到 M3Pro_navigation 包"
      log "       请按官方第 05 章启动导航；路网导航可能需要 roadnet 容器"
    fi
  fi
else
  log "===== 4/4 跳过导航（不需要 --nav）====="
  NAV_OK=1
fi

# ------------------------- 5. 汇总并决定是否启动 -------------------------

echo
log "===== 启动结果 ====="
[ "$AGENT_OK" = 1 ] && log "  [OK]   MicroROS 底盘代理（$BATTERY_TOPIC）" || log "  [失败] MicroROS 底盘代理（$BATTERY_TOPIC）"
[ "$BASE_OK" = 1 ] && log "  [OK]   底盘/里程计（$ODOM_TOPIC）" || log "  [失败] 底盘/里程计（$ODOM_TOPIC）"
if [ "$REQUIRE_CAMERA" = 1 ]; then
  [ "$CAMERA_OK" = 1 ] && log "  [OK]   深度相机（$CAMERA_TOPIC）" || log "  [失败] 深度相机（$CAMERA_TOPIC）"
else
  log "  [跳过] 深度相机（--no-camera）"
fi
if [ "$REQUIRE_NAV" = 1 ]; then
  [ "$NAV_OK" = 1 ] && log "  [OK]   导航（$NAV_ACTION）" || log "  [失败] 导航（$NAV_ACTION）"
else
  log "  [跳过] 导航（未指定 --nav）"
fi

if [ "$AGENT_OK" != 1 ] || [ "$BASE_OK" != 1 ] || [ "$CAMERA_OK" != 1 ] || [ "$NAV_OK" != 1 ]; then
  echo
  log "存在未就绪的必需驱动，不启动 voice_agent_m3pro.py。"
  log "请查看 $LOG_DIR/ 下对应日志，或先运行：bash start_voice_agent.sh --text --dry-run"
  exit 1
fi

echo
log "所有必需驱动已启动成功。"
run_python_agent
