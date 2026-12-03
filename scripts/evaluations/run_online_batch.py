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

# Worker sempre attivi da subito (GPU 1 è libera ora: ~18-19 GB ciascuno su 48 GB)
PRIMARY_WORKERS = [
    ("1", 8000),
    ("1", 8001),
]

# Worker dinamici su GPU 0: restano in attesa e partono AUTOMATICAMENTE
# non appena GPU 0 si libera (senza toccare GPU 0 finché è occupata).
DYNAMIC_GPU0_WORKERS = [
    ("0", 8002),
    ("0", 8003),
]

# Parametri di rilevamento automatico liberazione GPU 0
AUTO_CLAIM_GPU0 = True
GPU0_MIN_FREE_GB = 40.0         # Soglia VRAM libera su GPU 0 (su 48 GB) per avviare 2 worker
GPU0_POLL_INTERVAL_SEC = 60     # Controlla nvidia-smi ogni 60 secondi
GPU0_STABLE_CHECKS = 3          # Richiede 3 check consecutivi liberi (3 min) per evitare falsi positivi tra due run

# Sfalsa di 15s l'avvio dei worker sulla stessa GPU per evitare picchi di I/O e EGL
START_STAGGER_SEC = 15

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
# 2. INSERISCI QUI I MODELLI DA VALUTARE STANOTTE
#    Consiglio: metti prima il checkpoint #1 di tutti e 5 i modelli, poi i ckpt #2
# ==============================================================================
MODELS_TO_EVALUATE: List[OnlineEvalModel] = [
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--58500_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--40500_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_LR5e_5_ACC1_BES16_R64_A16_D005_90k--image_aug--40500_chkpt",
        n_tasks=100,
        envs=("full_dr",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--44000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights_camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--60000_chkpt",
        n_tasks=100,
        envs=("clean",)
    ),
    OnlineEvalModel(
        path="openvla-7b+prob3_pick_place+b8+lr-5e-05+lora-r64+dropout-0.05--v9.0_lights+camera_LR5e_5_ACC1_BES16_R64_A32_D005_60k--image_aug--60000_chkpt",
        n_tasks=100,
        envs=("clean",)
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
# 4. ESECUZIONE JOB E WORKER LOOP SU CODA CONDIVISA
# ==============================================================================
def execute_single_job(
    job_idx: int,
    total_jobs: int,
    spec: OnlineEvalModel,
    env_mode: str,
    gpu_id: str,
    port: int,
    skip_existing: bool,
    smoke_mode: bool = False,
) -> dict:
    t0 = time.monotonic()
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

        subprocess.run(cmd, cwd=str(THESIS_ROOT), env=env, check=True)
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


def worker_loop(
    gpu_id: str,
    port: int,
    initial_delay: float,
    job_queue: queue.Queue,
    total_jobs: int,
    summaries: list[dict],
    summary_file: Path,
    skip_existing: bool,
    smoke_mode: bool,
) -> None:
    """Ciclo worker: pesca job dalla coda condivisa finché non è vuota."""
    if initial_delay > 0:
        time.sleep(initial_delay)

    while True:
        try:
            job_idx, spec, env_mode = job_queue.get_nowait()
        except queue.Empty:
            return

        try:
            res = execute_single_job(
                job_idx, total_jobs, spec, env_mode, gpu_id, port, skip_existing, smoke_mode
            )
            with _summary_lock:
                summaries.append(res)
                summary_file.write_text(json.dumps(summaries, indent=4, ensure_ascii=False), encoding="utf-8")
        finally:
            job_queue.task_done()


def gpu0_watcher_and_launcher(
    job_queue: queue.Queue,
    total_jobs: int,
    summaries: list[dict],
    summary_file: Path,
    skip_existing: bool,
) -> None:
    """
    Monitora GPU 0 in background senza interferire con eventuali processi in corso.
    Quando GPU 0 risulta libera (>= GPU0_MIN_FREE_GB) per GPU0_STABLE_CHECKS controlli
    consecutivi E ci sono ancora job in coda, avvia automaticamente i worker su GPU 0.
    """
    consecutive_free = 0
    while not job_queue.empty():
        free_gb = get_gpu_free_vram_gb("0")
        if free_gb is not None and free_gb >= GPU0_MIN_FREE_GB:
            consecutive_free += 1
            print(
                f"[GPU 0 Watcher] GPU 0 libera ({free_gb:.1f} GB) — "
                f"check {consecutive_free}/{GPU0_STABLE_CHECKS} (job rimanenti in coda: {job_queue.qsize()})"
            )
            if consecutive_free >= GPU0_STABLE_CHECKS:
                remaining = job_queue.qsize()
                if remaining == 0:
                    return
                n_to_spawn = min(len(DYNAMIC_GPU0_WORKERS), remaining)
                chosen = DYNAMIC_GPU0_WORKERS[:n_to_spawn]
                print("\n" + "=" * 76)
                print(
                    f"[GPU 0 Watcher] GPU 0 CONFERMATA LIBERA! Attivo {n_to_spawn} worker aggiuntivi "
                    f"su GPU 0 (porte {[p for _, p in chosen]}) per i {remaining} job rimanenti!"
                )
                print("=" * 76 + "\n")

                with ThreadPoolExecutor(max_workers=n_to_spawn) as pool:
                    futs = [
                        pool.submit(
                            worker_loop,
                            gpu_id,
                            port,
                            i * START_STAGGER_SEC,
                            job_queue,
                            total_jobs,
                            summaries,
                            summary_file,
                            skip_existing,
                            False,
                        )
                        for i, (gpu_id, port) in enumerate(chosen)
                    ]
                    for f in futs:
                        f.result()
                return
        else:
            if consecutive_free > 0:
                print(f"[GPU 0 Watcher] GPU 0 tornata occupata ({free_gb} GB liberi), reset contatore.")
            consecutive_free = 0

        for _ in range(GPU0_POLL_INTERVAL_SEC):
            if job_queue.empty():
                return
            time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch orchestrator per online evaluation su GPU 1 con auto-claim di GPU 0 appena si libera."
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Valida tutti i path e lancia 2 job paralleli da 1 episodio (clean + full_dr) su GPU 1, poi ripulisce.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=len(PRIMARY_WORKERS),
        choices=[1, 2],
        help="Numero di worker primari su GPU 1 (default: 2).",
    )
    parser.add_argument(
        "--auto_gpu0",
        action=argparse.BooleanOptionalAction,
        default=AUTO_CLAIM_GPU0,
        help="Monitora GPU 0 e aggiunge 2 worker su GPU 0 appena si libera (default: True).",
    )
    parser.add_argument(
        "--skip_existing",
        action=argparse.BooleanOptionalAction,
        default=SKIP_EXISTING_COMPLETE,
        help="Salta job se esiste già evaluation_results_<base_tag>.json completo.",
    )
    args = parser.parse_args()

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

    free_gpu1 = get_gpu_free_vram_gb("1")
    if free_gpu1 is not None:
        print(f"[GPU 1 Check] VRAM libera: {free_gpu1:.1f} GB")
        min_req = 38.0 if args.workers == 2 else 20.0
        if free_gpu1 < min_req:
            print(f"[ATTENZIONE] GPU 1 ha {free_gpu1:.1f} GB liberi (< {min_req:.0f} GB consigliati).")

    active_primary = PRIMARY_WORKERS[: args.workers]
    if args.smoke_test:
        first_spec = MODELS_TO_EVALUATE[0]
        selected_jobs = [(first_spec, "clean"), (first_spec, "full_dr")][: args.workers]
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

    use_gpu0_watcher = (not args.smoke_test) and args.auto_gpu0 and (total_jobs > len(active_primary))
    mode_label = "SMOKE TEST (1 episodio/job + cleanup)" if args.smoke_test else f"BATCH NOTTURNO ({total_jobs} job)"

    print("=" * 76)
    print(f"AVVIO {mode_label}")
    print(f"  Worker attivi subito : {len(active_primary)} su GPU 1 (porte {[p for _, p in active_primary]})")
    print(f"  Auto-claim GPU 0     : {'ATTIVO (aggiungerà 2 worker su :8002/:8003 appena libera)' if use_gpu0_watcher else 'DISATTIVO'}")
    print(f"  Riepilogo master     : {summary_file}")
    print("=" * 76)

    t0_batch = time.monotonic()
    summaries: list[dict] = []

    max_threads = len(active_primary) + (1 if use_gpu0_watcher else 0)
    with ThreadPoolExecutor(max_workers=max_threads) as executor:
        futures = [
            executor.submit(
                worker_loop,
                gpu_id,
                port,
                i * START_STAGGER_SEC,
                job_queue,
                total_jobs,
                summaries,
                summary_file,
                args.skip_existing,
                args.smoke_test,
            )
            for i, (gpu_id, port) in enumerate(active_primary)
        ]
        if use_gpu0_watcher:
            futures.append(
                executor.submit(
                    gpu0_watcher_and_launcher,
                    job_queue,
                    total_jobs,
                    summaries,
                    summary_file,
                    args.skip_existing,
                )
            )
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