#!/usr/bin/env bash
# Pod start command: optional SSH access, then idle. Installs nothing and needs no network,
# so the running environment is exactly the image digest.
#
# RunPod injects PUBLIC_KEY (the account's registered SSH keys) when the pod is created
# with SSH enabled. Without it, no SSH daemon starts.
set -u

if [[ -n "${PUBLIC_KEY:-}" ]]; then
  mkdir -p /root/.ssh /run/sshd
  chmod 700 /root/.ssh
  printf '%s\n' "$PUBLIC_KEY" > /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys

  # Host keys are removed from the image so pods never share them; create per pod.
  ssh-keygen -A >/dev/null

  # SSH sessions do not inherit the container environment (image ENV such as
  # CUDA_VERSION / PYTHONUNBUFFERED, RunPod vars, secrets). Snapshot the full
  # environment for login and interactive shells so SSH-launched runs record the
  # same provenance. The file stays on the container disk, root-only.
  env_file=/etc/profile.d/msm-env.sh
  : > "$env_file"
  chmod 600 "$env_file"
  export -p | grep -v -E '^declare -x (PUBLIC_KEY|PWD|OLDPWD|SHLVL|HOME|_)=' >> "$env_file"
  grep -q 'msm-env.sh' /root/.bashrc 2>/dev/null \
    || echo "[ -f $env_file ] && . $env_file" >> /root/.bashrc

  /usr/sbin/sshd -e || echo "pod_start: sshd failed to start" >&2
fi

exec sleep infinity
