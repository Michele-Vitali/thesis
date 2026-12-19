import os
from pathlib import Path

import h5py
import numpy as np
import tensorflow_datasets as tfds
import tensorflow as tf


class Prob3PickPlace(tfds.core.GeneratorBasedBuilder):
    """Costruttore di dataset RLDS / TFDS per le dimostrazioni di pick-and-place del P-Rob3 simulato."""

    VERSION = tfds.core.Version("9.3.0")

    RELEASE_NOTES = {
        "9.3.0": "Light+Camera randomized two frames per gripper transition!",
    }

    # Struttura del dataset.
    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(256, 256, 3), dtype=np.uint8, encoding_format="jpeg"
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,), dtype=np.float32
                            ),
                            "reward": tfds.features.Scalar(
                                dtype=np.float32
                            ),
                            "discount": tfds.features.Scalar(
                                dtype=np.float32
                            ),
                            "is_first": tfds.features.Scalar(
                                dtype=np.bool_
                            ),
                            "is_last": tfds.features.Scalar(
                                dtype=np.bool_
                            ),
                            "is_terminal": tfds.features.Scalar(
                                dtype=np.bool_
                            ),
                            "language_instruction": tfds.features.Text(),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "file_path": tfds.features.Text(),
                            "demo_name": tfds.features.Text(),
                            "source": tfds.features.Text()
                        }
                    ),
                }
            )
        )

    # Generatori degli split.
    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Restituisce i generatori degli split."""
        hdf5_root = Path(os.environ["PROB3_HDF5_ROOT"])
        splits = []
        
        for split_name, hdf5_filename in [("train", "train.hdf5"), ("val", "val.hdf5")]:
            split_file = hdf5_root / hdf5_filename
            if split_file.is_file():
                with h5py.File(split_file, "r") as h5:
                    num_demos = len(h5["data"].keys()) if "data" in h5 else 0
                
                if num_demos > 0:
                    splits.append(
                        tfds.core.SplitGenerator(
                            name=split_name,
                            gen_kwargs={
                                "filepath": split_file,
                                "source_name": os.environ.get("PROB3_SOURCE_NAME", hdf5_root.name)
                            },
                        )
                    )

        return splits

    # Funzioni di supporto.
    @staticmethod
    def _decode_attribute(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    @staticmethod
    def _demo_sort_key(demo_name: str):
        try:
            return int(demo_name.split("_")[-1])
        except ValueError:
            return demo_name

    # Generazione RLDS.
    def _generate_examples(self, filepath=None, hdf5_paths=None, source_name="unknown"):
        if filepath is not None:
            if isinstance(filepath, (str, Path)):
                hdf5_paths = [filepath]
            else:
                hdf5_paths = filepath
        elif hdf5_paths is None:
            raise ValueError("Devi fornire 'filepath' o 'hdf5_paths'")

        for hdf5_path in hdf5_paths:
            hdf5_path = Path(hdf5_path)
            print(f"\nLettura di {hdf5_path}")

            with h5py.File(hdf5_path, "r") as file:
                if "data" not in file:
                    raise RuntimeError(f"Gruppo 'data' mancante in {hdf5_path}")

                data_group = file["data"]
                demo_names = sorted(data_group.keys(), key=self._demo_sort_key)
                print(f"Trovate {len(demo_names)} dimostrazioni.")

                for demo_name in demo_names:
                    demo = data_group[demo_name]
                    obs = demo["obs"]

                    # Caricamento delle osservazioni.
                    images = np.asarray(obs["agentview_rgb"], dtype=np.uint8)
                    joint_states = np.asarray(obs["joint_states"], dtype=np.float32)
                    gripper_states = np.asarray(obs["gripper_states"], dtype=np.float32)

                    # Caricamento delle azioni OpenVLA [dx, dy, dz, dRx, dRy, dRz, gripper].
                    actions = np.asarray(demo["actions_openvla"], dtype=np.float32)

                    # Caricamento delle reward.
                    rewards = np.asarray(demo["rewards"], dtype=np.float32)
                    num_steps = int(actions.shape[0])

                    if num_steps == 0:
                        continue

                    # Validazione delle forme dei dati.
                    lengths = {
                        "images": images.shape[0],
                        "joint_states": joint_states.shape[0],
                        "gripper_states": gripper_states.shape[0],
                        "actions": actions.shape[0],
                        "rewards": rewards.shape[0],
                    }

                    if any(value != num_steps for value in lengths.values()):
                        raise RuntimeError(f"Lunghezze incoerenti in {demo_name}: {lengths}")

                    if images.shape[1:] != (256, 256, 3):
                        raise RuntimeError(f"Forma dell'immagine in attesa non valida: {images.shape}")

                    if joint_states.shape[1:] != (6,):
                        raise RuntimeError(f"Forma dello stato articolare non valida: {joint_states.shape}")

                    if actions.shape[1:] != (7,):
                        raise RuntimeError(f"Forma dell'azione non valida: {actions.shape}")

                    # Creazione dello stato robotico a 7 dimensioni.
                    gripper_aperture = np.mean(gripper_states, axis=1, keepdims=True).astype(np.float32)
                    states = np.concatenate([joint_states, gripper_aperture], axis=1).astype(np.float32)

                    if states.shape != (num_steps, 7):
                        raise RuntimeError(f"Forma dello stato risultante non valida: {states.shape}")

                    # Gestione delle istruzioni in linguaggio naturale.
                    language_instruction = demo.attrs.get(
                        "language_instruction",
                        data_group.attrs.get("task", "Pick up the cube and place it at the center of the table"),
                    )
                    language_instruction = self._decode_attribute(language_instruction)

                    # Creazione dei singoli step per RLDS.
                    episode_steps = []

                    for step_index in range(num_steps):
                        is_first = (step_index == 0)
                        is_last = (step_index == num_steps - 1)

                        step = {
                            "observation": {
                                "image": images[step_index],
                                "state": states[step_index],
                            },
                            "action": actions[step_index],
                            "reward": np.float32(rewards[step_index]),
                            "discount": np.float32(0.0 if is_last else 1.0),
                            "is_first": is_first,
                            "is_last": is_last,
                            "is_terminal": is_last,
                            "language_instruction": language_instruction,
                        }

                        episode_steps.append(step)

                    # Configurazione finale dell'episodio.
                    episode_id = f"{hdf5_path.parent.name}__{demo_name}"
                    episode = {
                        "steps": episode_steps,
                        "episode_metadata": {
                            "file_path": str(hdf5_path),
                            "demo_name": demo_name,
                            "source": source_name
                        },
                    }

                    print(f"Sending {episode_id}: {num_steps} steps")
                    yield episode_id, episode