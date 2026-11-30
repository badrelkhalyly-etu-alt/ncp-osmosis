#!/usr/bin/env bash
# Import a locally built image into every worker of a kind-provisioned cluster (Docker Desktop) without the
# kind CLI: one temporary privileged loader pod per worker (busybox + the node's own ctr binary), then deleted.
# Usage: experiments/kubernetes_validation/load_image.sh ncp-osmosis/node-agent:0.2
set -euo pipefail
export MSYS_NO_PATHCONV=1
IMG="${1:-ncp-osmosis/node-agent:0.2}"; NS=ncp-osmosis
TAR="${TMPDIR:-/tmp}/ncp-image.tar"
docker save "$IMG" -o "$TAR"
kubectl get ns "$NS" >/dev/null 2>&1 || kubectl create ns "$NS"
WORKERS=$(kubectl get nodes --no-headers -o custom-columns=N:.metadata.name | grep -v control-plane)
for n in $WORKERS; do
cat <<YAML | kubectl apply -f - >/dev/null
apiVersion: v1
kind: Pod
metadata: {name: img-loader-$n, namespace: $NS, labels: {app: img-loader}}
spec:
  nodeName: $n
  restartPolicy: Never
  containers:
    - name: loader
      image: busybox:1.36
      command: ["sh", "-c", "sleep 1800"]
      securityContext: {privileged: true}
      volumeMounts: [{name: ctr, mountPath: /usr/local/bin/ctr}, {name: run, mountPath: /run/containerd}, {name: work, mountPath: /work}]
  volumes:
    - {name: ctr, hostPath: {path: /usr/local/bin/ctr, type: File}}
    - {name: run, hostPath: {path: /run/containerd}}
    - {name: work, emptyDir: {}}
YAML
done
kubectl -n $NS wait --for=condition=Ready pod -l app=img-loader --timeout=180s >/dev/null
for n in $WORKERS; do
  kubectl -n $NS cp "$TAR" "img-loader-$n:/work/img.tar"
  kubectl -n $NS exec "img-loader-$n" -- sh -c "ctr --address /run/containerd/containerd.sock -n k8s.io images import /work/img.tar >/dev/null && ctr --address /run/containerd/containerd.sock -n k8s.io images ls -q | grep -c '$IMG'" | sed "s/^/$n: /"
done
kubectl -n $NS delete pod -l app=img-loader --wait=false >/dev/null
