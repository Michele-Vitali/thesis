# This script is directly taken from the OpenVLA github repository and modified as needed.

"""
deploy.py

Provide a lightweight server/client implementation for deploying OpenVLA models (through the HF AutoClass API) over a
REST API. This script implements *just* the server, with specific dependencies and instructions below.

Dependencies:
    => Server (runs OpenVLA model on GPU): `pip install uvicorn fastapi json-numpy`

Changes w.r.t. the previous version:
    * The model loading / LoRA merging lives in vla_runtime.SwappableVLA (shared with the offline evaluation).
    * New endpoint POST /swap {"adapter_path": "..."}: merges another adapter into the ALREADY LOADED base model, so
      evaluating N checkpoints needs ONE server process instead of N (no 15 GB re-load per checkpoint).
"""

# ruff: noqa: E402
import json_numpy

import scripts.expert.settings as settings

json_numpy.patch()
import json
import logging
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import draccus
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

# get_openvla_prompt / SYSTEM_PROMPT are re-exported so other modules importing them from here keep working.
from scripts.evaluations.vla_runtime import SYSTEM_PROMPT, SwappableVLA, get_openvla_prompt  # noqa: F401


# === Server Interface ===
class OpenVLAServer:
    def __init__(self, openvla_path: str | Path, adapter_path: str | Path | None = None,
                 attn_implementation: str | None = "flash_attention_2"):
        """
        A simple server for OpenVLA models; exposes `/act` to predict an action for a given image + instruction.
            => Takes in {"image": np.ndarray, "instruction": str, "unnorm_key": Optional[str]}
            => Returns  {"action": np.ndarray}
        and `/swap` to load another LoRA adapter without restarting the process.
            => Takes in {"adapter_path": str}
        """
        self.openvla_path = openvla_path
        self.runtime = SwappableVLA(openvla_path, attn_implementation=attn_implementation)

        # Merge the LoRA adapter at runtime (point 4: the merged model has zero LoRA overhead per forward pass).
        self.runtime.swap(adapter_path)

        model_name = Path(adapter_path).name if adapter_path else Path(openvla_path).name
        print(f"Loaded server with model: {model_name}")

    @property
    def adapter_path(self):
        return self.runtime.adapter_path

    def predict_action(self, payload: dict[str, Any]) -> JSONResponse:
        try:
            if double_encode := "encoded" in payload:
                # Support cases where `json_numpy` is hard to install, and numpy arrays are "double-encoded" as strings
                assert len(payload.keys()) == 1, "Only uses encoded payload!"
                payload = json.loads(payload["encoded"])

            # Parse payload components
            image, instruction = payload["image"], payload["instruction"]
            unnorm_key = payload.get("unnorm_key", None)

            # Run VLA Inference (the lock guarantees we never predict while an adapter swap is in progress)
            with self.runtime.lock:
                action = self.runtime.predict_single_official(image, instruction, unnorm_key)

            if double_encode:
                return JSONResponse({"action": json_numpy.dumps(action)})
            else:
                return JSONResponse({"action": action})
        except Exception as e:
            logging.error(traceback.format_exc())
            logging.warning("Your request threw an error; make sure your request complies with the expected format:\n"
                "{'image': np.ndarray, 'instruction': str}\nYou can optionally an `unnorm_key: str` to specific the dataset statistics you want to use for "
                "de-normalizing the output actions."
            )

            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    def swap(self, payload: dict[str, Any]) -> JSONResponse:
        """Hot-swap the LoRA adapter: POST /swap {"adapter_path": "/abs/path/to/adapter"}."""
        try:
            adapter_path = payload.get("adapter_path")
            self.runtime.swap(adapter_path)
            return JSONResponse({"status": "OK", "adapter": str(self.adapter_path) if self.adapter_path else None})
        except Exception as e:
            logging.error(traceback.format_exc())
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    def run(self, host: str = settings.server_host, port: int = settings.server_port) -> None:
        self.app = FastAPI()
        self.app.post("/act")(self.predict_action)
        self.app.post("/swap")(self.swap)
        self.app.get("/health")(self.health)
        print("=" * 60)
        print("[SERVER DEBUG] Host:", repr(host))
        print("[SERVER DEBUG] Port:", repr(port))
        print("=" * 60)
        uvicorn.run(self.app, host=host, port=port, access_log=False)

    def health(self):
        return {"status": "OK", "model": str(self.openvla_path), "adapter": str(self.adapter_path) if self.adapter_path else None}

@dataclass
class DeployConfig:
    # fmt: off
    openvla_path: Union[str, Path] = settings.openvla_path              # If no model is passed, use the fallback model in the settings file!
    adapter_path: Union[str, Path] = settings.adapters_root

    # Server Configuration
    host: str = settings.server_host                                    # Host IP Address
    port: int = settings.server_port                                    # Host Port

    # fmt: on


def run_server_with_cfg(cfg: DeployConfig) -> None:
    server = OpenVLAServer(openvla_path=cfg.openvla_path, adapter_path=cfg.adapter_path)
    server.run(host=cfg.host, port=cfg.port)

@draccus.wrap()
def deploy(cfg: DeployConfig) -> None:
    run_server_with_cfg(cfg)


if __name__ == "__main__":
    deploy()