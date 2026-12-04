#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import List, Optional

# ==============================================================================
# 1. PERCORSI E CONFIGURAZIONE HARDWARE
# ==============================================================================
THESIS_ROOT = Path.home() / "Scrivania" / "thesis"
PYTHON_BIN = THESIS_ROOT / "venv_openvla" / "bin" / "python"
EVAL_SCRIPT = THESIS_ROOT / "scripts" / "evaluations" / "evaluate_model.py"
ADAPTERS_ROOT = THESIS_ROOT / "adapters" / "openvla"
BATCH_SUMMARY_DIR = THESIS_ROOT / "evaluations" / "online_batches"

# 4 slot dinamici (max 2 eval per GPU da 48 GB, ~16-18 GB ciascuna).
# Ogni slot resta in attesa passiva finché la propria GPU non ha >= MIN_FREE_VRAM_PER_EVAL_GB.
ALL_WORKERS = [
    ("0", 8012),
    ("0", 8013),
    ("1", 8010),
    ("1", 8011),
]

MIN_FREE_VRAM_PER_EVAL_GB = 20.0    # 16 GB reali + ~4 GB margine picco caricamento/EGL
GPU_POLL_INTERVAL_SEC = 30          # Controlla nvidia-smi ogni 30 secondi
GPU_STABLE_CHECKS = 2               # 2 check consecutivi liberi (30s) per evitare falsi positivi tra due run
VRAM_SETTLE_SEC = 45                # Attesa dopo l'avvio prima di far leggere la VRAM all'altro slot della stessa GPU

# False = NON sovrascrive mai file esistenti: se esiste già evaluation_results_<tag>.json,
#         aggiunge automaticamente un suffisso univoco con timestamp (_YYYYMMDD_HHMMSS).
# True  = se esiste già evaluation_results_<base_tag>.json completo, salta il job.
SKIP_EXISTING_COMPLETE = False

# Continua con i modelli successivi anche se un singolo job dovesse fallire
CONTINUE_ON_ERROR = True


@dataclass(frozen=True)
class OnlineEvalModel:
    """Configurazione di un checkpoint (o modello zero-shot) da valutare."""
    path: str                               # Nome cartella dentro ADAPTERS_ROOT oppure path assoluto
    n_tasks: int = 100                      # Numero di episodi Sobol 6D per ciascun ambiente
    tag_prefix: str = ""                    # Prefisso opzionale nel nome file (es. "v9_best")
    envs: tuple[str, ...] = ("clean", "full_dr")
    zero_shot: bool = False
    unnorm_key: Optional[str] = None        # None -> usa settings.unnorm_key


# ==============================================================================
# 2. MODELLI DA VALUTARE
# ==============================================================================
MODELS_TO_EVALUATE: List[OnlineEvalModel] = [
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--54000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--31500_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--45000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--32000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--40000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--24000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--40000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--40000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--24000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--76500_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--31500_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--76500_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--58500_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--60000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--48000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--56000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--56000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--52000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--48000_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
]


# ==============================================================================
# 3. RISOLUZIONE PATH, MONITOR GPU E TAG UNIVOCO
# ==============================================================================
_tag_lock = threading.Lock()
_reserved_tags: set[tuple[Path, str]] = set()
_summary_lock = threading.Lock()


def resolve_model_dir(spec: OnlineEvalModel) -> tuple[Optional[Path], Path]:
    """Ritorna (cli_model_path, output_dir_attesa) replicando la logica di evaluate_model.py."""
    if spec.zero_shot and not spec.path:
        return None, ADAPTERS_ROOT / "zero_shot_openvla-7b"

    raw = Path(spec.path)
    model_dir = (raw if raw.is_absolute() else (ADAPTERS_ROOT / raw)).resolve()

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Cartella modello/adapter non trovata: {model_dir}")

    has_adapter = (model_dir / "adapter_config.json").is_file()
    has_base = (model_dir / "config.json").is_file()
    if not has_adapter and not has_base:
        raise FileNotFoundError(
            f"Né adapter_config.json né config.json trovati dentro: {model_dir}"
        )

    is_base = spec.zero_shot or has_base
    out_dir = (ADAPTERS_ROOT / f"zero_shot_{model_dir.name}") if is_base else model_dir
    return model_dir, out_dir


def get_gpu_free_vram_gb(gpu_index: str) -> Optional[float]:
    """Legge la VRAM libera in GB per la GPU specificata tramite nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == str(gpu_index):
                return float(parts[1]) / 1024.0
    except Exception:
        pass
    return None


def build_unique_eval_tag(
    out_dir: Path,
    base_tag: str,
    expected_tasks: int,
    skip_existing: bool,
) -> tuple[str, bool]:
    """
    Garantisce che `evaluation_results_<eval_tag>.json` e `success_rate_<eval_tag>.svg`
    non sovrascrivano MAI file già presenti in `out_dir`.
    """
    with _tag_lock:
        base_json = out_dir / f"evaluation_results_{base_tag}.json"
        if skip_existing and base_json.is_file():
            try:
                existing = json.loads(base_json.read_text(encoding="utf-8"))
                if isinstance(existing, list) and len(existing) >= expected_tasks:
                    return base_tag, True
            except Exception:
                pass

        candidate = base_tag
        if (
            not (out_dir / f"evaluation_results_{candidate}.json").exists()
            and (out_dir, candidate) not in _reserved_tags
        ):
            _reserved_tags.add((out_dir, candidate))
            return candidate, False

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = f"{base_tag}_{ts}"
        counter = 2
        while (
            (out_dir / f"evaluation_results_{candidate}.json").exists()
            or (out_dir, candidate) in _reserved_tags
        ):
            candidate = f"{base_tag}_{ts}_{counter}"
            counter += 1

        _reserved_tags.add((out_dir, candidate))
        return candidate, False


# ==============================================================================
# 4. ESECUZIONE JOB E WORKER DINAMICI SU VRAM
# ==============================================================================
def wait_for_gpu_slot(gpu_id: str, port: int, job_queue: queue.Queue) -> bool:
    """
    Attende in polling passivo finché la GPU non ha almeno MIN_FREE_VRAM_PER_EVAL_GB
    per GPU_STABLE_CHECKS controlli consecutivi. Ritorna False se la coda si svuota.
    """
    consecutive_free = 0
    announced_wait = False

    while not job_queue.empty():
        free_gb = get_gpu_free_vram_gb(gpu_id)
        if free_gb is not None and free_gb >= MIN_FREE_VRAM_PER_EVAL_GB:
            consecutive_free += 1
            print(
                f"[GPU {gpu_id} | :{port}] VRAM libera: {free_gb:.1f} GB "
                f"(check {consecutive_free}/{GPU_STABLE_CHECKS} | coda: {job_queue.qsize()})"
            )
            if consecutive_free >= GPU_STABLE_CHECKS:
                return True
        else:
            if consecutive_free > 0:
                print(f"[GPU {gpu_id} | :{port}] VRAM tornata a {free_gb} GB (< {MIN_FREE_VRAM_PER_EVAL_GB:.0f} GB), reset check.")
            elif not announced_wait:
                free_str = f"{free_gb:.1f} GB" if free_gb is not None else "N/D"
                print(
                    f"[GPU {gpu_id} | :{port}] In attesa di VRAM libera "
                    f"(attuale: {free_str}, richiesta: >= {MIN_FREE_VRAM_PER_EVAL_GB:.0f} GB)..."
                )
                announced_wait = True
            consecutive_free = 0

        for _ in range(GPU_POLL_INTERVAL_SEC):
            if job_queue.empty():
                return False
            time.sleep(1)

    return False


def execute_single_job(
    job_idx: int,
    total_jobs: int,
    spec: OnlineEvalModel,
    env_mode: str,
    gpu_id: str,
    port: int,
    skip_existing: bool,
    smoke_mode: bool = False,
    admission_lock: Optional[threading.Lock] = None,
) -> dict:
    t0 = time.monotonic()
    release_needed = admission_lock is not None
    try:
        cli_model_path, out_dir = resolve_model_dir(spec)
        out_dir.mkdir(parents=True, exist_ok=True)

        effective_tasks = 1 if smoke_mode else spec.n_tasks
        prefix = "SMOKE_TEST" if smoke_mode else spec.tag_prefix.strip()
        parts = [p for p in (prefix, env_mode, f"n{effective_tasks}") if p]
        base_tag = "_".join(parts)

        eval_tag, should_skip = build_unique_eval_tag(
            out_dir, base_tag, effective_tasks, skip_existing=(False if smoke_mode else skip_existing)
        )
        result_json = out_dir / f"evaluation_results_{eval_tag}.json"
        result_svg = out_dir / f"success_rate_{eval_tag}.svg"

        model_label = cli_model_path.name if cli_model_path else "zero_shot_openvla-7b"
        if should_skip:
            if release_needed:
                admission_lock.release()
                release_needed = False
            print(f"[{job_idx}/{total_jobs}] [SKIP] {model_label} | env={env_mode} -> {result_json.name} già presente")
            return _summarize_json(model_label, env_mode, eval_tag, result_json, status="SKIPPED", elapsed=0.0)

        cmd = [
            str(PYTHON_BIN),
            str(EVAL_SCRIPT),
            "--n_tasks", str(effective_tasks),
            "--port", str(port),
            "--no-render",
            "--eval_tag", eval_tag,
            "--domain_rand" if env_mode == "full_dr" else "--no-domain_rand",
        ]
        if cli_model_path is not None:
            cmd.extend(["--model", str(cli_model_path)])
        if spec.zero_shot:
            cmd.append("--zero_shot")
        if spec.unnorm_key:
            cmd.extend(["--unnorm_key", spec.unnorm_key])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["OMP_NUM_THREADS"] = "2"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{THESIS_ROOT}:{existing_pp}".strip(":")

        print(
            f"\n[{job_idx}/{total_jobs}] [GPU {gpu_id} | :{port}] AVVIO: {model_label}\n"
            f"    Env: {env_mode} | Episodi: {effective_tasks} | File: {result_json.name}"
        )

        proc = subprocess.Popen(cmd, cwd=str(THESIS_ROOT), env=env)

        # Mantiene il lock per GPU finché il processo non ha allocato la sua VRAM (~16 GB),
        # così l'altro slot sulla stessa GPU legge la VRAM aggiornata prima di decidere se partire.
        if release_needed:
            deadline = time.monotonic() + VRAM_SETTLE_SEC
            while time.monotonic() < deadline and proc.poll() is None:
                time.sleep(1.0)
            admission_lock.release()
            release_needed = False

        retcode = proc.wait()
        if retcode != 0:
            raise subprocess.CalledProcessError(retcode, cmd)

        elapsed = time.monotonic() - t0
        if not result_json.is_file():
            raise RuntimeError(f"JSON non generato: {result_json}")

        summary = _summarize_json(model_label, env_mode, eval_tag, result_json, status="OK", elapsed=elapsed)
        print(
            f"[{job_idx}/{total_jobs}] [GPU {gpu_id}] COMPLETATO in {elapsed / 60:.1f} min: "
            f"{model_label} ({env_mode}) -> SR = {summary.get('success_rate_pct', 0.0):.1f}% "
            f"({summary.get('successes', 0)}/{summary.get('n_episodes', 0)}) | {result_json.name}"
        )

        if smoke_mode:
            result_json.unlink(missing_ok=True)
            result_svg.unlink(missing_ok=True)

        return summary

    except Exception as exc:
        elapsed = time.monotonic() - t0
        model_label = Path(spec.path).name if spec.path else "zero_shot_openvla-7b"
        print(f"[{job_idx}/{total_jobs}] [GPU {gpu_id}] ERRORE su {model_label} ({env_mode}): {exc}", file=sys.stderr)
        if smoke_mode or not CONTINUE_ON_ERROR:
            raise
        return {
            "model": model_label,
            "env": env_mode,
            "status": f"FAILED: {exc}",
            "elapsed_sec": round(elapsed, 1),
        }
    finally:
        if release_needed:
            admission_lock.release()


def _summarize_json(model_label: str, env_mode: str, eval_tag: str, json_path: Path, status: str, elapsed: float) -> dict:
    if not json_path.is_file():
        return {
            "model": model_label,
            "env": env_mode,
            "eval_tag": eval_tag,
            "json_path": str(json_path),
            "status": "MISSING_JSON",
            "elapsed_sec": round(elapsed, 1),
        }
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    n_tot = len(rows)
    n_succ = sum(1 for r in rows if r.get("success") is True)
    sr = (n_succ / n_tot * 100.0) if n_tot > 0 else 0.0
    mean_err = sum(float(r.get("error", 0.0)) for r in rows) / max(n_tot, 1)
    mean_steps = sum(int(r.get("model_steps", 0)) for r in rows) / max(n_tot, 1)
    return {
        "model": model_label,
        "env": env_mode,
        "eval_tag": eval_tag,
        "json_path": str(json_path),
        "status": status,
        "n_episodes": n_tot,
        "successes": n_succ,
        "success_rate_pct": round(sr, 2),
        "mean_error": round(mean_err, 5),
        "mean_steps": round(mean_steps, 1),
        "elapsed_sec": round(elapsed, 1),
    }


def dynamic_worker_loop(
    gpu_id: str,
    port: int,
    gpu_lock: threading.Lock,
    job_queue: queue.Queue,
    total_jobs: int,
    summaries: list[dict],
    summary_file: Path,
    skip_existing: bool,
    smoke_mode: bool,
) -> None:
    """
    Worker on-demand: acquisisce il lock della propria GPU, aspetta che ci siano almeno
    MIN_FREE_VRAM_PER_EVAL_GB liberi, pesca un job solo quando c'è spazio reale e lo avvia.
    """
    while not job_queue.empty():
        gpu_lock.acquire()
        lock_held = True
        try:
            if job_queue.empty():
                return
            if not wait_for_gpu_slot(gpu_id, port, job_queue):
                return
            try:
                job_idx, spec, env_mode = job_queue.get_nowait()
            except queue.Empty:
                return

            # Trasferisce la proprietà del lock a execute_single_job, che lo rilascerà dopo VRAM_SETTLE_SEC
            lock_held = False
            try:
                res = execute_single_job(
                    job_idx,
                    total_jobs,
                    spec,
                    env_mode,
                    gpu_id,
                    port,
                    skip_existing,
                    smoke_mode,
                    admission_lock=gpu_lock,
                )
                with _summary_lock:
                    summaries.append(res)
                    summary_file.write_text(json.dumps(summaries, indent=4, ensure_ascii=False), encoding="utf-8")
            finally:
                job_queue.task_done()
        finally:
            if lock_held:
                gpu_lock.release()


def main() -> None:
    global MIN_FREE_VRAM_PER_EVAL_GB
    parser = argparse.ArgumentParser(
        description="Batch orchestrator dinamico: occupa gli slot su GPU 0 e GPU 1 man mano che si libera VRAM."
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Valida tutti i path e lancia 1 job di test da 1 episodio appena c'è uno slot libero, poi ripulisce.",
    )
    parser.add_argument(
        "--max_per_gpu",
        type=int,
        default=2,
        choices=[1, 2],
        help="Numero massimo di worker paralleli per singola GPU (default: 2 -> max 4 totali).",
    )
    parser.add_argument(
        "--min_free_gb",
        type=float,
        default=MIN_FREE_VRAM_PER_EVAL_GB,
        help=f"Soglia minima di VRAM libera in GB per avviare una eval (default: {MIN_FREE_VRAM_PER_EVAL_GB}).",
    )
    parser.add_argument(
        "--skip_existing",
        action=argparse.BooleanOptionalAction,
        default=SKIP_EXISTING_COMPLETE,
        help="Salta job se esiste già evaluation_results_<base_tag>.json completo.",
    )
    args = parser.parse_args()

    MIN_FREE_VRAM_PER_EVAL_GB = args.min_free_gb

    if not MODELS_TO_EVALUATE:
        print("Nessun modello configurato in MODELS_TO_EVALUATE. Aggiungi i checkpoint nello script e rilancia.")
        return

    if not PYTHON_BIN.is_file():
        raise FileNotFoundError(f"Interprete venv non trovato: {PYTHON_BIN}")
    if not EVAL_SCRIPT.is_file():
        raise FileNotFoundError(f"Script evaluate_model.py non trovato: {EVAL_SCRIPT}")

    # 1. Validazione preventiva di TUTTI i modelli prima di iniziare
    all_jobs: list[tuple[OnlineEvalModel, str]] = []
    for spec in MODELS_TO_EVALUATE:
        resolve_model_dir(spec)
        if not spec.envs:
            raise ValueError(f"Nessun ambiente specificato per {spec.path}")
        for env_mode in spec.envs:
            if env_mode not in ("clean", "full_dr"):
                raise ValueError(f"Ambiente non valido '{env_mode}' (usa 'clean' o 'full_dr')")
            all_jobs.append((spec, env_mode))

    # Seleziona al massimo `max_per_gpu` worker per ciascuna GPU
    counts_per_gpu: dict[str, int] = {}
    active_workers: list[tuple[str, int]] = []
    for gpu_id, port in ALL_WORKERS:
        if counts_per_gpu.get(gpu_id, 0) < args.max_per_gpu:
            active_workers.append((gpu_id, port))
            counts_per_gpu[gpu_id] = counts_per_gpu.get(gpu_id, 0) + 1

    gpu_locks = {gpu_id: threading.Lock() for gpu_id in counts_per_gpu}

    if args.smoke_test:
        first_spec = MODELS_TO_EVALUATE[0]
        selected_jobs = [(first_spec, first_spec.envs[0])]
    else:
        selected_jobs = all_jobs

    job_queue: queue.Queue = queue.Queue()
    for idx, (spec, env_mode) in enumerate(selected_jobs, start=1):
        job_queue.put((idx, spec, env_mode))

    total_jobs = len(selected_jobs)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    BATCH_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    summary_file = BATCH_SUMMARY_DIR / (
        f"smoke_batch_{batch_id}.json" if args.smoke_test else f"online_batch_{batch_id}.json"
    )

    mode_label = "SMOKE TEST (1 episodio + cleanup)" if args.smoke_test else f"BATCH DINAMICO ({total_jobs} job)"

    print("=" * 76)
    print(f"AVVIO {mode_label}")
    for gpu_id in sorted(counts_per_gpu):
        free_gb = get_gpu_free_vram_gb(gpu_id)
        ports = [p for g, p in active_workers if g == gpu_id]
        free_str = f"{free_gb:.1f} GB" if free_gb is not None else "N/D"
        print(f"  GPU {gpu_id} (porte {ports}) -> VRAM libera attuale: {free_str}")
    print(f"  Soglia avvio slot    : >= {MIN_FREE_VRAM_PER_EVAL_GB:.1f} GB liberi (x{GPU_STABLE_CHECKS} check)")
    print(f"  Riepilogo master     : {summary_file}")
    print("=" * 76)

    t0_batch = time.monotonic()
    summaries: list[dict] = []

    with ThreadPoolExecutor(max_workers=len(active_workers)) as executor:
        futures = [
            executor.submit(
                dynamic_worker_loop,
                gpu_id,
                port,
                gpu_locks[gpu_id],
                job_queue,
                total_jobs,
                summaries,
                summary_file,
                args.skip_existing,
                args.smoke_test,
            )
            for gpu_id, port in active_workers
        ]
        for fut in futures:
            fut.result()

    if args.smoke_test:
        summary_file.unlink(missing_ok=True)

    total_min = (time.monotonic() - t0_batch) / 60.0
    print("\n" + "=" * 76)
    if args.smoke_test:
        print(f"SMOKE TEST SUPERATO CON SUCCESSO IN {total_min:.1f} min! (File temporanei ripuliti)")
        print("Puoi lanciare la coda completa senza --smoke_test dentro tmux.")
    else:
        print(f"RIEPILOGO FINALE BATCH (Durata totale: {total_min:.1f} min)")
        print("-" * 76)
        for s in summaries:
            if "success_rate_pct" in s:
                print(
                    f"  {s['model']:<58} | {s['env']:<7} | "
                    f"SR: {s['success_rate_pct']:5.1f}% ({s['successes']}/{s['n_episodes']}) | {s['eval_tag']}"
                )
            else:
                print(f"  {s['model']:<58} | {s['env']:<7} | {s['status']}")
    print("=" * 76)


if __name__ == "__main__":
    main()