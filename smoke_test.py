"""Smoke-test the pipeline as a script (faster than nbconvert) and generate the figures.

Run from repo root: python smoke_test.py
Produces: figures/01_pca_grid_k1_to_k4.png, 02_silhouette_sweep.png,
          03_kmeans_on_pca.png, 04_pca_vs_umap.png
"""
import itertools
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def load_genome(path):
    with open(path) as f:
        lines = f.readlines()
    seq = "".join(L.strip() for L in lines if not L.startswith(">")).lower()
    return "".join(c for c in seq if c in "acgt")


def split_into_fragments(seq, n=300, max_fragments=None, random_state=42):
    n_full = len(seq) // n
    fragments = [seq[i * n : (i + 1) * n] for i in range(n_full)]
    if max_fragments is not None and len(fragments) > max_fragments:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(fragments), size=max_fragments, replace=False)
        fragments = [fragments[i] for i in idx]
    return fragments


def all_kmers(k):
    return ["".join(t) for t in itertools.product("acgt", repeat=k)]


def build_kmer_table(fragments, k):
    kmers = all_kmers(k)
    km2c = {km: j for j, km in enumerate(kmers)}
    table = np.zeros((len(fragments), len(kmers)), dtype=np.int32)
    for i, frag in enumerate(fragments):
        c = Counter(frag[p : p + k] for p in range(len(frag) - k + 1))
        for km, cnt in c.items():
            j = km2c.get(km)
            if j is not None:
                table[i, j] = cnt
    return pd.DataFrame(table, columns=kmers)


def main():
    t_total = time.time()

    print("Loading genomes...")
    genomes = {
        "C_crescentus": load_genome(DATA_DIR / "ccrescentus.fa"),
        "E_coli_K12": load_genome(DATA_DIR / "ecoli_k12.fa"),
    }
    for n, s in genomes.items():
        print(f"  {n}: {len(s):,} bp")

    fragments = {
        n: split_into_fragments(s, 300, max_fragments=3000)
        for n, s in genomes.items()
    }
    for n, f in fragments.items():
        print(f"  {n}: {len(f)} fragments")

    print("\nBuilding k-mer tables...")
    K_VALUES = [1, 2, 3, 4]
    freq = {n: {k: build_kmer_table(fragments[n], k) for k in K_VALUES} for n in genomes}
    std = {n: {k: pd.DataFrame(StandardScaler().fit_transform(freq[n][k].values),
                               columns=freq[n][k].columns)
               for k in K_VALUES} for n in genomes}

    print("\nFigure 1: PCA grid k=1..4 ...")
    pcas = {n: {} for n in genomes}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for r, name in enumerate(genomes):
        for c, k in enumerate(K_VALUES):
            pca = PCA(n_components=2, random_state=RANDOM_STATE)
            coords = pca.fit_transform(std[name][k].values)
            pcas[name][k] = (pca, coords)
            ax = axes[r, c]
            ax.scatter(coords[:, 0], coords[:, 1], s=2, alpha=0.4)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.set_title(f"{name.replace('_',' ')} | k={k} | EV={pca.explained_variance_ratio_.sum():.2%}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_pca_grid_k1_to_k4.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Figure 2: silhouette sweep on k=3 ...")
    sil_scores = {n: {} for n in genomes}
    for name in genomes:
        X = std[name][3].values
        # use up to 3000 — already subsampled
        for k_c in range(2, 11):
            km = KMeans(n_clusters=k_c, random_state=RANDOM_STATE, n_init=10)
            labels = km.fit_predict(X)
            sil_scores[name][k_c] = silhouette_score(X, labels)
            print(f"    {name} k_c={k_c}: sil={sil_scores[name][k_c]:.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, name in zip(axes, genomes):
        ks = list(sil_scores[name].keys())
        vs = list(sil_scores[name].values())
        ax.plot(ks, vs, marker="o")
        best_k = ks[int(np.argmax(vs))]
        ax.axvline(best_k, color="red", linestyle="--", alpha=0.5, label=f"peak: k={best_k}")
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel("Silhouette score")
        ax.set_title(f"{name.replace('_',' ')} — k=3 features")
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_silhouette_sweep.png", dpi=150, bbox_inches="tight")
    plt.close()

    K_FINAL = {n: max(sil_scores[n].items(), key=lambda kv: kv[1])[0] for n in genomes}
    print(f"Selected k_clusters: {K_FINAL}")

    print("Figure 3: K-Means colored on PCA ...")
    km_results = {}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, name in zip(axes, genomes):
        X = std[name][3].values
        km = KMeans(n_clusters=K_FINAL[name], random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        km_results[name] = labels
        _, coords = pcas[name][3]
        ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=4, alpha=0.6)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_title(f"{name.replace('_',' ')} | K-Means k_c={K_FINAL[name]} on k=3")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_kmeans_on_pca.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Figure 4: PCA vs UMAP ...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for r, name in enumerate(genomes):
        X = std[name][3].values
        _, pca_coords = pcas[name][3]
        labels = km_results[name]
        t0 = time.time()
        reducer = umap.UMAP(n_components=2, random_state=RANDOM_STATE, n_neighbors=15, min_dist=0.1)
        umap_coords = reducer.fit_transform(X)
        print(f"    UMAP {name} ({X.shape[0]} pts): {time.time()-t0:.1f}s")
        axes[r, 0].scatter(pca_coords[:, 0], pca_coords[:, 1], c=labels, cmap="tab10", s=4, alpha=0.6)
        axes[r, 0].set_xlabel("PC1"); axes[r, 0].set_ylabel("PC2")
        axes[r, 0].set_title(f"{name.replace('_',' ')} — PCA")
        axes[r, 1].scatter(umap_coords[:, 0], umap_coords[:, 1], c=labels, cmap="tab10", s=4, alpha=0.6)
        axes[r, 1].set_xlabel("UMAP-1"); axes[r, 1].set_ylabel("UMAP-2")
        axes[r, 1].set_title(f"{name.replace('_',' ')} — UMAP")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_pca_vs_umap.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nTotal time: {time.time()-t_total:.1f}s")
    print("All figures saved to figures/")


if __name__ == "__main__":
    main()
