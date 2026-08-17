#!/usr/bin/env bash
set -eo pipefail

PROJECT_ROOT=/data/yihao/codes/MobileManiBench
ASSETS_ROOT="$PROJECT_ROOT/Assets"
CONDA_ROOT=/root/miniconda3
SCENE_COUNT="${1:-4}"
OUTPUT_ROOT="${2:-$PROJECT_ROOT/outputs/g1_scene_visualizations}"
SEED="${3:-20260807}"
ROBOT_YAW="${4:-180.0}"

ROOM_DIR="$ASSETS_ROOT/room/GenieSim"

if [[ ! "$SCENE_COUNT" =~ ^[1-9][0-9]*$ ]] || (( SCENE_COUNT > 4 )); then
    echo "SCENE_COUNT must be an integer from 1 to 4." >&2
    exit 2
fi

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate internutopia
set -u

cd "$PROJECT_ROOT/unimanip/rsl_ppo"
mkdir -p "$OUTPUT_ROOT"

mapfile -t ROOM_FILES < <(
    python -c "import pathlib, random; random.seed($SEED); root=pathlib.Path('$ROOM_DIR'); files=sorted(set(root.rglob('scene.usda')) | set(root.rglob('*_scene.usda'))); print(*random.sample(files, $SCENE_COUNT), sep='\\n')"
)

for sequence in "${!ROOM_FILES[@]}"; do
    room_file="${ROOM_FILES[$sequence]}"
    room_name="${room_file#"$ROOM_DIR"/}"
    room_name="${room_name%.usda}"
    room_name="${room_name//\//_}"

    case "$room_file" in
        *base_factory_scene.usda)
            room_translation=(10.9 4.6 0.0)
            room_yaw=90.0
            ;;
        *sofa_table_scene.usda)
            room_translation=(11.0 4.6 0.0)
            room_yaw=90.0
            ;;
        *drawer_home_task/scene.usda)
            room_translation=(-4.6 1.5 0.0)
            room_yaw=-90.0
            ;;
        *wipe_dirt/scene.usda)
            room_translation=(9.8 -11.5 0.0)
            room_yaw=90.0
            ;;
        *)
            echo "No benchmark transform is configured for $room_file" >&2
            exit 3
            ;;
    esac

    scene_dir=$(printf '%s/scene_%02d_%s' "$OUTPUT_ROOT" "$sequence" "$room_name")
    echo "[INFO] Rendering $room_name -> $scene_dir"
    python visualize_g1_scene.py \
        --headless \
        --resolution 520 \
        --rt_subframes 2 \
        --assets_root "$ASSETS_ROOT" \
        --room_usd "$room_file" \
        --room_translation "${room_translation[@]}" \
        --room_yaw "$room_yaw" \
        --robot_yaw "$ROBOT_YAW" \
        --output_dir "$scene_dir" \
        --robot_usd g1_robot_rotate/g1_robot.usd \
        --robot_cameras

    for expected_file in \
        overview.png front.png g1_closeup.png \
        head_rgb.png head_depth.png head_depth.npy \
        arm_rgb.png arm_depth.png arm_depth.npy \
        visualization.json; do
        if [[ ! -s "$scene_dir/$expected_file" ]]; then
            echo "Missing or empty render output: $scene_dir/$expected_file" >&2
            exit 4
        fi
    done
done

echo "[DONE] Rendered ${#ROOM_FILES[@]} random G1 scenes into $OUTPUT_ROOT"
