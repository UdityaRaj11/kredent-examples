# Groq Agent Studio — Kredent Multi-Agent Reference App

A pure client-side multi-agent operations assistant built with **Streamlit**, **Groq** (`llama-3.3-70b-versatile` + deterministic `OfflineFallbackPlanner`), and **`kredent-sdk`**.

- **Website & Docs:** https://kredentdev.netlify.app
- **Developer Console:** https://kredentconsole.netlify.app

This example demonstrates Kredent's core thesis: **the agent app holds zero Control Plane tokens, policy bundles, or audit DB access**. Every tool call passes through Kredent Gateway with short-lived `EdDSA` JWTs and 2-hop attenuated delegations (`usr_vp_ops -> groq-orchestrator -> groq-research-agent / groq-operator-agent`).

## Quickstart (Hosted Cloud)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Bootstrap the 3 agents, 2-hop delegations, tools, and `policy.rego` against your Control Plane & Gateway:
   ```bash
   export KREDENT_TOKEN="<your-control-plane-token>"
   python bootstrap_cloud.py \
     --cp-url https://<your-cp-url> \
     --gateway-url https://<your-gw-url> \
     --downstream-base-url https://your-downstream-demo.example.com
   ```
3. Launch the Streamlit Studio:
   ```bash
   streamlit run streamlit_app.py
   ```
4. Open the **Kredent Developer Console** (`https://kredentconsole.netlify.app`) side-by-side to approve paused requests (`202 awaiting_approval`) and inspect the hash-chained evidence log.
