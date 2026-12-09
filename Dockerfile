# Eval image: Inspect AI + vLLM for the untouched AFT/MSM baseline.
# Train / Axolotl is intentionally excluded (separate CUDA stack).
#
# Base pin (linux/amd64, CUDA 12.8.1, vllm==0.10.2):
#   vllm/vllm-openai:v0.10.2
#   digest sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6

ARG VLLM_IMAGE=vllm/vllm-openai@sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6
FROM ${VLLM_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/hf \
    PILOT_DIR=/workspace/data \
    OUTPUTS_DIR=/workspace/outputs \
    VLLM_BASE_DIGEST=sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6 \
    INSPECT_AI_GIT=f0f7a7197fe3f71da9e44448b95725ba2ea3db21

WORKDIR /app

# Install from exact pins + lock constraints (exclude local file:// / editable base-image lines).
COPY requirements-eval.txt requirements-eval.lock /tmp/
RUN python3 -m pip install --upgrade pip \
    && grep -E '^[A-Za-z0-9_.-]+==' /tmp/requirements-eval.lock > /tmp/constraints.txt \
    && python3 -m pip install -r /tmp/requirements-eval.txt -c /tmp/constraints.txt \
    && python3 -m pip uninstall -y PyGObject pygobject \
    && python3 -m pip check \
    && python3 -c "import inspect_ai, vllm, transformers, peft, datasets; \
print('inspect_ai', inspect_ai.__version__); \
print('vllm', vllm.__version__); \
print('transformers', transformers.__version__); \
print('openai', __import__('openai').__version__); \
print('anthropic', __import__('anthropic').__version__)"

# Pod access tooling (SSH, tmux, rsync), frozen into the image rather than installed at boot.
# Placed after the pip layer so the dependency layers stay byte-identical.
# Host keys are deleted here and generated per pod by scripts/pod_start.sh.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-server tmux rsync \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/ssh/ssh_host_* \
    && sed -i -E 's/^#?PasswordAuthentication .*/PasswordAuthentication no/' /etc/ssh/sshd_config \
    && sed -i -E 's/^#?PermitRootLogin .*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config \
    && command -v tmux rsync && test -x /usr/sbin/sshd

COPY . /app
RUN chmod +x /app/scripts/*.sh \
    && python3 -m pip install --no-deps -e /app \
    && python3 -m pip check \
    && python3 -c "from msm.inspect_tasks import baseline_untouched; print('task', baseline_untouched)" \
    && python3 -c "from msm.eval.run_eval import parse_args; \
a=parse_args(['--smoke']); assert a.models==[]; \
b=parse_args([]); assert b.models==[]; print('cli_defaults_ok')"

# Do not inherit the vLLM OpenAI API-server entrypoint. The pod starts SSH when RunPod
# passes PUBLIC_KEY, then idles; exec in and run the project scripts.
ENTRYPOINT []
CMD ["/app/scripts/pod_start.sh"]
