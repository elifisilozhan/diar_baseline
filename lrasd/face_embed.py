"""Face identity embedding for every LR-ASD face track (FaceNet, VGGFace2).

For each clip: takes up to --n frames per track (speaking frames first), crops the
face box from the clip video, embeds it with FaceNet and stores the L2-normalised
mean embedding per track.  Output: <out_dir>/<clip>.npz with
  emb   (n_tracks, 512)  mean embedding (zeros where no crop was found)
  valid (n_tracks,)      True if at least one crop was embedded
  ncrop (n_tracks,)      number of crops used
Frame numbers in tracks.pckl are at 25 fps (LR-ASD converts the video to 25 fps),
so frame k is taken from the clip at time k / 25 s.
Usage: python face_embed.py [--workers 8]
"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

H0 = Path.home()
p = argparse.ArgumentParser()
p.add_argument("--clips_dir", default=str(H0 / "LR-ASD/clips"))
p.add_argument("--asd_dir", default=str(H0 / "LR-ASD/results"))
p.add_argument("--out_dir", default=str(H0 / "LR-ASD/face_emb"))
p.add_argument("--n", type=int, default=10, help="frames per track")
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
FPS = 25.0


def embed_clip(clip):
    out = Path(a.out_dir) / f"{clip}.npz"
    if out.exists():
        return clip, "zaten var"
    torch.set_num_threads(1)
    from facenet_pytorch import InceptionResnetV1
    model = InceptionResnetV1(pretrained="vggface2").eval()

    d = Path(a.asd_dir) / clip
    tracks = pickle.load(open(d / "tracks.pckl", "rb"))
    scores = pickle.load(open(d / "scores.pckl", "rb"))
    cap = cv2.VideoCapture(str(Path(a.clips_dir) / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS

    need = {}  # native frame number -> list of (track index, bbox)
    for i, t in enumerate(tracks):
        f = np.asarray(t["track"]["frame"])
        b = np.asarray(t["track"]["bbox"])
        s = np.asarray(scores[i], dtype=float) if i < len(scores) else np.zeros(0)
        k = min(len(f), len(s))
        speak = np.where(s[:k] > 0)[0]
        cand = speak if len(speak) >= a.n else np.arange(len(f))
        pick = cand[np.linspace(0, len(cand) - 1, min(a.n, len(cand))).round().astype(int)]
        for j in np.unique(pick):
            n_nat = int(round(f[j] / FPS * fps))
            need.setdefault(n_nat, []).append((i, b[j]))

    crops = {i: [] for i in range(len(tracks))}
    last = max(need) if need else -1
    n = 0
    while n <= last:
        if not cap.grab():
            break
        if n in need:
            ok, frame = cap.retrieve()
            if ok:
                H, W = frame.shape[:2]
                for i, (x1, y1, x2, y2) in need[n]:
                    m = 0.1 * max(x2 - x1, y2 - y1)
                    x1, y1 = int(max(0, x1 - m)), int(max(0, y1 - m))
                    x2, y2 = int(min(W, x2 + m)), int(min(H, y2 + m))
                    if x2 - x1 < 10 or y2 - y1 < 10:
                        continue
                    img = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (160, 160)).astype(np.float32)
                    crops[i].append((img - 127.5) / 128.0)
        n += 1
    cap.release()

    emb = np.zeros((len(tracks), 512), dtype=np.float32)
    ncrop = np.zeros(len(tracks), dtype=int)
    with torch.no_grad():
        for i, cs in crops.items():
            if not cs:
                continue
            x = torch.from_numpy(np.stack(cs)).permute(0, 3, 1, 2)
            e = model(x).numpy()
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            m = e.mean(0)
            emb[i] = m / np.linalg.norm(m)
            ncrop[i] = len(cs)
    np.savez(out, emb=emb, valid=ncrop > 0, ncrop=ncrop)
    return clip, f"{len(tracks)} iz, {(ncrop > 0).sum()} gomuldu"


if __name__ == "__main__":
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    clips = sorted(d.name for d in Path(a.asd_dir).iterdir() if (d / "tracks.pckl").exists())
    with Pool(a.workers) as pool:
        for clip, msg in pool.imap_unordered(embed_clip, clips):
            print(clip, msg, flush=True)
