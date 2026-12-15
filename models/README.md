# Model inventory

Model weights and third-party checkouts are stored locally. Each analysis
records the versions and available hashes of the files it uses.

| Model | Purpose | Location |
| --- | --- | --- |
| MediaPipe Pose Landmarker Full | Body landmarks, world coordinates, and the teacher silhouette | `models/pose_landmarker_full.task` |
| MediaPipe Hand Landmarker | Hand landmarks, world coordinates, and handedness. Used when hand tracking is enabled. | `models/hand_landmarker.task` |
| EnvisionHGDetector 3.0.8 LightGBM | Local body-gesture candidate detection for the research codebook | Bundled in `.runtime/envision/` |
| OpenFace 2.2 assets | Native facial landmarks, head pose, and facial action units | `external/OpenFace/` |
| HMAD sequence models | Local smile and eyebrow states derived from OpenFace observations | `external/HMAD/models/` |
| Grounding DINO Tiny | Optional teaching-aid detector | `models/hf-cache/` |

The two standalone MediaPipe bundles below are the only `.task` files used by
the project. See [setup instructions](../README.md#install-or-restore-dependencies)
for the native, Envision, and optional object model installations.

```sh
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o models/pose_landmarker_full.task
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o models/hand_landmarker.task
shasum -a 256 models/pose_landmarker_full.task models/hand_landmarker.task
```

Expected SHA-256 hashes for the versioned bundles:

```text
5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1  pose_landmarker_full.task
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
```

See [third-party sources and licensing](../docs/third_party.md).
