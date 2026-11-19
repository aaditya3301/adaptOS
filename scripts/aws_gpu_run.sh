#!/usr/bin/env bash
# Run AdaptOS pipeline steps on a temporary AWS GPU instance, logging into the LOCAL MLflow.
# Each argument is one `python -m` command, run in order:
#
#   scripts/aws_gpu_run.sh "adaptos.training.train_adapter --adapter all --device cuda --backend qlora"
#   scripts/aws_gpu_run.sh "adaptos.evaluation.evaluate --adapter all --device cuda --with-baseline"
#   scripts/aws_gpu_run.sh "adaptos.training.train_adapter --adapter sql --device cuda --backend qlora" \
#                          "adaptos.evaluation.evaluate --adapter sql --device cuda"
#
# How it works:
#   1. launches a g4dn.xlarge (NVIDIA T4) from the AWS Deep Learning AMI; SSH allowed from your IP only
#   2. copies the source code (git-tracked files only; no data, no venv)
#   3. opens an SSH reverse tunnel so the instance reaches your MLflow at localhost:5000
#   4. rebuilds the datasets (same pinned revisions -> same dataset versions), then runs the commands
#   5. terminates the instance on exit, success or failure; it also self-terminates after
#      MAX_MINUTES as a safety net
#
# Needs: AWS CLI configured, a G-instance vCPU quota >= 4, and the local stack running
# (python tasks.py up).
set -euo pipefail
export MSYS_NO_PATHCONV=1   # stop Git Bash on Windows from rewriting /dev/... arguments

INSTANCE_TYPE=${INSTANCE_TYPE:-g4dn.xlarge}
MAX_MINUTES=${MAX_MINUTES:-120}
KEY_NAME=adaptos-gpu
KEY="$HOME/.ssh/$KEY_NAME.pem"
SG_NAME=adaptos-ssh
AMI_PATTERN='Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.* (Ubuntu 22.04)*'

[ $# -ge 1 ] || { echo "usage: $0 \"<module> <args>\" [...]   (see header)"; exit 2; }
COMMANDS=""
for cmd in "$@"; do
  [[ "$cmd" =~ ^adaptos\.[a-z_.]+( [A-Za-z0-9_.=:/ -]*)?$ ]] || { echo "refusing command: $cmd"; exit 2; }
  COMMANDS+=" && python -m $cmd"
done

cd "$(git rev-parse --show-toplevel)"
MLFLOW_VERSION=$(sed -n 's/.*mlflow==\([0-9.]*\).*/\1/p' docker/mlflow.Dockerfile)
GIT_COMMIT="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain)" ]; then GIT_COMMIT+="-dirty"; fi
log() { echo "[aws-gpu] $*"; }

curl -sf http://localhost:5000/health >/dev/null || { log "MLflow is not running; run: python tasks.py up"; exit 1; }

# --- SSH key and firewall (created once, reused afterwards)
if ! aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
  mkdir -p "$HOME/.ssh"
  aws ec2 create-key-pair --key-name "$KEY_NAME" --key-type ed25519 \
    --query KeyMaterial --output text | tr -d '\r' > "$KEY"
  chmod 600 "$KEY"
  log "created key pair $KEY_NAME"
fi
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$VPC" \
    --description "AdaptOS GPU training: SSH from owner IP only" --query GroupId --output text)
fi
MYIP=$(curl -s https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 \
  --cidr "$MYIP/32" >/dev/null 2>&1 || true   # already allowed

# --- Launch
AMI=$(aws ec2 describe-images --owners amazon \
  --filters "Name=name,Values=$AMI_PATTERN" Name=state,Values=available Name=architecture,Values=x86_64 \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
USERDATA=$(printf '#!/bin/bash\nshutdown -h +%s\n' "$MAX_MINUTES")  # CLI base64-encodes it
IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --key-name "$KEY_NAME" \
  --security-group-ids "$SG" --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3,DeleteOnTermination=true}' \
  --user-data "$USERDATA" \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=adaptos-gpu-train},{Key=project,Value=adaptos}]' \
  --query 'Instances[0].InstanceId' --output text)
trap 'log "terminating $IID"; aws ec2 terminate-instances --instance-ids "$IID" >/dev/null' EXIT
log "launched $IID ($INSTANCE_TYPE, $AMI); self-terminates after $MAX_MINUTES min"
aws ec2 wait instance-running --instance-ids "$IID"
IP=$(aws ec2 describe-instances --instance-ids "$IID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=30 "ubuntu@$IP")
# Wait until SSH works AND the GPU driver answers (the first seconds after boot are flaky).
GPU=""
for _ in $(seq 1 40); do
  GPU=$("${SSH[@]}" 'nvidia-smi --query-gpu=name --format=csv,noheader' 2>/dev/null) && [ -n "$GPU" ] && break
  sleep 10
done
[ -n "$GPU" ] || { log "instance never became reachable"; exit 1; }
log "connected to $IP: $GPU"

# --- Code + environment
git ls-files -co --exclude-standard | tar -czf - -T - \
  | "${SSH[@]}" 'rm -rf adaptos && mkdir adaptos && tar -xzf - -C adaptos'
"${SSH[@]}" "source /opt/pytorch/bin/activate && cd adaptos \
  && pip install -q -e '.[data,train,gpu]' \
  && pip uninstall -q -y mlflow mlflow-skinny && pip install -q 'mlflow-skinny==$MLFLOW_VERSION'" \
  2>&1 | grep -viE 'warning|notice|dependency (resolver|conflicts)|requires pyarrow' || true

# --- Data + requested steps. Reverse tunnels give the instance the local MLflow (5000) and the
# request log in Postgres (5432, read for user corrections), without exposing either publicly.
DB_URL="postgresql://${POSTGRES_USER:-adaptos}:${POSTGRES_PASSWORD:-adaptos}@localhost:5432/adaptos"
"${SSH[@]}" -o ExitOnForwardFailure=yes -R 5000:localhost:5000 -R 5432:localhost:5432 \
  "source /opt/pytorch/bin/activate && cd adaptos \
   && export PYTHONUTF8=1 MLFLOW_DISABLE_AGENT_HINT=1 \
      ADAPTOS_MLFLOW_TRACKING_URI=http://localhost:5000 ADAPTOS_DATABASE_URL=$DB_URL \
      ADAPTOS_GIT_COMMIT=$GIT_COMMIT \
   && python -m adaptos.data.pipeline --task all $COMMANDS"
log "all steps finished"
