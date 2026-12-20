#!/usr/bin/env bash
# Run a command so that it can only see ONE physical GPU (meow2 GPU-quota workaround).
#
# Why: Isaac Sim's GL interop creates an EGL/OpenGL context on the default EGL device (physical GPU 0) no matter what
# CUDA_VISIBLE_DEVICES says. meow2's GPU policy (`gpu-policy`) counts that tiny graphics context as using a second GPU,
# so one training job is charged (2+0.2)*2 = 4.4x instead of 1.2x.
# How: an unprivileged user + mount namespace with a private /dev that contains only /dev/nvidia<g> (plus nvidiactl,
# uvm, modeset), the same way rootless containers pass a single GPU. Inside, that GPU is CUDA device 0.
# usage: scripts/gpu_isolate.sh <nvidia-smi GPU index> <command> [args...]
# Note: the /dev/nvidia<minor> number is NOT the nvidia-smi index on meow2 (index 2 is /dev/nvidia0), so the minor is
# looked up through the GPU UUID in /proc/driver/nvidia/gpus/*/information.
set -euo pipefail
idx=$1; shift
uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$idx" '$1==i{print $2}')
[ -n "$uuid" ] || { echo "gpu_isolate: no GPU with nvidia-smi index $idx" >&2; exit 2; }
g=$(grep -l "$uuid" /proc/driver/nvidia/gpus/*/information | xargs grep -h "Device Minor" | awk '{print $NF}')
[ -e "/dev/nvidia$g" ] || { echo "gpu_isolate: /dev/nvidia$g (GPU $idx, $uuid) does not exist" >&2; exit 2; }
stage=$(mktemp -d "${TMPDIR:-/tmp}/gpu_isolate.XXXXXX")
exec unshare --user --map-root-user --mount --propagation private bash -c '
set -euo pipefail
g=$1; stage=$2; shift 2  # $1 is now the nvidia-smi index
mount -t tmpfs -o mode=755 tmpfs "$stage"
for n in null zero full random urandom tty nvidiactl nvidia-uvm nvidia-uvm-tools nvidia-modeset "nvidia$g"; do
  [ -e "/dev/$n" ] || continue
  touch "$stage/$n"; mount --bind "/dev/$n" "$stage/$n"
done
for d in shm pts mqueue hugepages; do
  [ -d "/dev/$d" ] || continue
  mkdir -p "$stage/$d"; mount --rbind "/dev/$d" "$stage/$d"
done
ln -s /proc/self/fd "$stage/fd"; ln -s /proc/self/fd/0 "$stage/stdin"
ln -s /proc/self/fd/1 "$stage/stdout"; ln -s /proc/self/fd/2 "$stage/stderr"
[ -e /dev/ptmx ] && ln -s pts/ptmx "$stage/ptmx"
mount --move "$stage" /dev
rmdir "$stage" 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=0 T1RL_PHYSICAL_GPU=$1
shift
exec "$@"
' gpu_isolate "$g" "$stage" "$idx" "$@"
