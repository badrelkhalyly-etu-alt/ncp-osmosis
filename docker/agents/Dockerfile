# NCP-Osmosis World-B agent image (Kubernetes deployment validation / 7-FIX). Torch-free: node agents (Resource Agent + vinfra),
# relocatable application services, and the in-cluster probe. World-A code is present only as a library
# dependency of the controller classes; no plant or Physical Edge is ever run in the cluster.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir "numpy>=1.26,<3" "scipy>=1.11,<2" "paho-mqtt>=2.0,<3"
COPY ncp_paths.py /app/
COPY communication /app/communication
COPY game_theory /app/game_theory
COPY orchestration/multi_agent /app/orchestration/multi_agent
COPY simulators/virtual_edge_fog /app/simulators/virtual_edge_fog
COPY consensus /app/consensus
COPY simulators/physical_edge /app/simulators/physical_edge
COPY simulators/physical_world /app/simulators/physical_world
COPY orchestration/services /app/orchestration/services
ENV PYTHONUNBUFFERED=1
USER 65534:65534
ENTRYPOINT ["python", "orchestration/services/node_main.py"]
