"""Klasifikasi ekspresi wajah berbasis PCA (Principal Component Analysis).

Pelatihan (`fit`) memakai scikit-learn (StandardScaler + PCA), sedangkan
inferensi (`transform`, `predict_proba`, `predict_one_detailed`, `load_npz`)
berjalan 100% dengan NumPy murni agar ringan untuk deployment serverless.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    """Menormalisasi setiap baris vektor menjadi panjang unit (L2=1)."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 1e-12).astype(np.float32)


class PCAClassifier:
    """Classifier berbasis proyeksi PCA di subspace fitur HOG."""

    def __init__(
        self,
        n_components: Union[float, int] = 250,
        method: str = "knn",
        n_neighbors: int = 15,
        metric: str = "cosine",
        class_balance_alpha: float = 0.5,
        skip_top_pcs: int = 5,
        whiten_power: float = 0.4,
    ) -> None:
        if method not in ("knn", "centroid", "subspace"):
            raise ValueError("method harus 'knn', 'centroid', atau 'subspace'")
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric harus 'cosine' atau 'euclidean'")

        self.n_components = n_components
        self.method = method
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.class_balance_alpha = class_balance_alpha
        self.skip_top_pcs = skip_top_pcs
        self.whiten_power = whiten_power

        # Parameter scikit-learn (hanya terisi saat fit() di lingkungan lokal)
        self.scaler = None
        self.pca = None
        self.subspace_pcas_: Dict[str, object] = {}

        # Array NumPy murni untuk inferensi cepat tanpa scikit-learn
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_scale_: np.ndarray | None = None
        self.pca_mean_: np.ndarray | None = None
        self.pca_components_: np.ndarray | None = None
        self.pca_explained_variance_ratio_: np.ndarray | None = None
        self.n_pca_components_: int = 0
        self.skip_pcs_: int = 0
        self.pc_scale_: np.ndarray | None = None
        self.classes_: List[str] = []
        self.X_pca_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.centroids_: Dict[str, np.ndarray] = {}
        self.class_weights_: Dict[str, float] = {}

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        """Standardisasi fitur (X - mean) / scale."""
        mean = getattr(self, "scaler_mean_", None)
        scale = getattr(self, "scaler_scale_", None)
        if mean is not None and scale is not None:
            return ((X - mean) / scale).astype(np.float32)
        if self.scaler is not None:
            return self.scaler.transform(X).astype(np.float32)
        raise RuntimeError("Model belum dilatih.")

    def _pca_raw_project(self, X_scaled: np.ndarray) -> np.ndarray:
        """Proyeksi ke ruang komponen utama PCA secara linear."""
        pca_mean = getattr(self, "pca_mean_", None)
        pca_comp = getattr(self, "pca_components_", None)
        if pca_mean is not None and pca_comp is not None:
            return ((X_scaled - pca_mean) @ pca_comp.T).astype(np.float32)
        if self.pca is not None:
            return self.pca.transform(X_scaled).astype(np.float32)
        raise RuntimeError("Model belum dilatih.")

    def _project_subspace(self, Z_raw: np.ndarray) -> np.ndarray:
        """Menerapkan skip_top_pcs, power-whitening, dan normalisasi L2 pada vektor PCA."""
        Z_sub = Z_raw[:, self.skip_pcs_ :]
        if self.pc_scale_ is not None:
            Z_sub = Z_sub * self.pc_scale_
        Z_sub = Z_sub.astype(np.float32)
        if self.metric == "cosine":
            Z_sub = _l2_normalize(Z_sub)
        return Z_sub

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PCAClassifier":
        """Melatih StandardScaler, PCA, dan membangun indeks subspace kelas."""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)
        self.scaler_mean_ = np.asarray(self.scaler.mean_, dtype=np.float32)
        scale = np.asarray(self.scaler.scale_, dtype=np.float32)
        self.scaler_scale_ = np.where(scale == 0, 1.0, scale).astype(np.float32)

        n_samples, n_features = X_scaled.shape
        max_components = min(n_samples, n_features)

        n_comp = self.n_components
        if isinstance(n_comp, int) and n_comp > max_components:
            n_comp = max_components

        solver = (
            "covariance_eigh"
            if isinstance(n_comp, int) and n_samples > n_features
            else "full"
        )
        self.pca = PCA(n_components=n_comp, svd_solver=solver)
        Z_raw = self.pca.fit_transform(X_scaled).astype(np.float32)

        self.pca_mean_ = np.asarray(self.pca.mean_, dtype=np.float32)
        self.pca_components_ = np.asarray(self.pca.components_, dtype=np.float32)
        self.pca_explained_variance_ratio_ = np.asarray(
            self.pca.explained_variance_ratio_, dtype=np.float32
        )
        self.n_pca_components_ = int(self.pca.n_components_)

        total_pcs = Z_raw.shape[1]
        self.skip_pcs_ = self.skip_top_pcs if total_pcs > self.skip_top_pcs + 5 else 0

        if self.whiten_power > 0:
            ev = np.maximum(self.pca.explained_variance_[self.skip_pcs_ :], 1e-6)
            self.pc_scale_ = (ev ** (-self.whiten_power)).astype(np.float32)
        else:
            self.pc_scale_ = None

        Z_train = self._project_subspace(Z_raw)
        self.X_pca_train_ = Z_train
        self.y_train_ = y
        self.classes_ = sorted(np.unique(y).tolist())

        # Hitung bobot keseimbangan kelas untuk mengurangi bias kelas mayoritas
        total = len(y)
        n_cls = len(self.classes_)
        self.class_weights_ = {}
        for cls in self.classes_:
            count = max(int(np.sum(y == cls)), 1)
            self.class_weights_[cls] = float((total / (n_cls * count)) ** self.class_balance_alpha)

        # Hitung centroid per kelas di ruang PCA
        self.centroids_ = {}
        for cls in self.classes_:
            c_vec = Z_train[y == cls].mean(axis=0, keepdims=True)
            if self.metric == "cosine":
                c_vec = _l2_normalize(c_vec)
            self.centroids_[cls] = c_vec.ravel().astype(np.float32)

        # Opsional: subspace PCA per kelas jika memakai metode reconstruction error
        self.subspace_pcas_ = {}
        if self.method == "subspace":
            sub_dim = min(40, max_components)
            for cls in self.classes_:
                cls_data = X_scaled[y == cls]
                k_cls = min(sub_dim, cls_data.shape[0] - 1)
                self.subspace_pcas_[cls] = PCA(
                    n_components=max(k_cls, 1),
                    svd_solver="covariance_eigh" if cls_data.shape[0] > n_features else "full",
                ).fit(cls_data)

        return self

    def save_npz(self, path: Union[str, Path]) -> None:
        """Menyimpan bobot inferensi ke format NPZ ringkas (tanpa ketergantungan scikit-learn)."""
        if self.X_pca_train_ is None or self.y_train_ is None:
            raise RuntimeError("Model belum dilatih.")
        label_to_idx = {cls: i for i, cls in enumerate(self.classes_)}
        y_train_idx = np.array([label_to_idx[str(lbl)] for lbl in self.y_train_], dtype=np.uint8)
        centroids_mat = np.vstack([self.centroids_[cls] for cls in self.classes_]).astype(np.float32)
        class_weights_vec = np.array([self.class_weights_[cls] for cls in self.classes_], dtype=np.float32)

        np.savez_compressed(
            str(path),
            scaler_mean=self.scaler_mean_,
            scaler_scale=self.scaler_scale_,
            pca_mean=self.pca_mean_,
            pca_components=self.pca_components_,
            pca_explained_variance_ratio=self.pca_explained_variance_ratio_,
            pc_scale=self.pc_scale_ if self.pc_scale_ is not None else np.array([], dtype=np.float32),
            X_pca_train=self.X_pca_train_.astype(np.float32),
            y_train_idx=y_train_idx,
            classes=np.array(self.classes_),
            centroids=centroids_mat,
            class_weights=class_weights_vec,
            meta=np.array(
                [
                    self.n_pca_components_,
                    self.skip_pcs_,
                    self.n_neighbors,
                    self.whiten_power,
                    self.class_balance_alpha,
                ],
                dtype=np.float32,
            ),
            method=np.array([self.method, self.metric]),
        )

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "PCAClassifier":
        """Memuat model inferensi ringkas NPZ menggunakan NumPy murni."""
        data = np.load(str(path), allow_pickle=False)
        meta = data["meta"]
        method_arr = data["method"]

        obj = cls(
            n_components=int(meta[0]),
            method=str(method_arr[0]),
            n_neighbors=int(meta[2]),
            metric=str(method_arr[1]),
            class_balance_alpha=float(meta[4]),
            skip_top_pcs=int(meta[1]),
            whiten_power=float(meta[3]),
        )
        obj.scaler_mean_ = data["scaler_mean"].astype(np.float32)
        obj.scaler_scale_ = data["scaler_scale"].astype(np.float32)
        obj.pca_mean_ = data["pca_mean"].astype(np.float32)
        obj.pca_components_ = data["pca_components"].astype(np.float32)
        obj.pca_explained_variance_ratio_ = data["pca_explained_variance_ratio"].astype(np.float32)
        obj.n_pca_components_ = int(meta[0])
        obj.skip_pcs_ = int(meta[1])
        pc_scale = data["pc_scale"]
        obj.pc_scale_ = pc_scale.astype(np.float32) if pc_scale.size > 0 else None

        obj.classes_ = [str(c) for c in data["classes"].tolist()]
        obj.X_pca_train_ = data["X_pca_train"].astype(np.float32)
        y_idx = data["y_train_idx"]
        obj.y_train_ = np.array([obj.classes_[int(i)] for i in y_idx])

        centroids_mat = data["centroids"].astype(np.float32)
        cw_vec = data["class_weights"].astype(np.float32)
        obj.centroids_ = {c: centroids_mat[i] for i, c in enumerate(obj.classes_)}
        obj.class_weights_ = {c: float(cw_vec[i]) for i, c in enumerate(obj.classes_)}
        return obj

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Memproyeksikan fitur HOG ke ruang PCA yang telah dinormalisasi."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self._standardize(X)
        Z_raw = self._pca_raw_project(X_scaled)
        return self._project_subspace(Z_raw)

    def _predict_proba_chunk(
        self, Z_chunk: np.ndarray, X_scaled_chunk: np.ndarray | None = None
    ) -> np.ndarray:
        """Menghitung probabilitas untuk satu batch kecil agar hemat memori."""
        n_samples = Z_chunk.shape[0]
        n_classes = len(self.classes_)
        probs = np.zeros((n_samples, n_classes), dtype=np.float32)

        if self.method == "subspace" and X_scaled_chunk is not None:
            errs = np.zeros((n_samples, n_classes), dtype=np.float32)
            for j, cls in enumerate(self.classes_):
                pca_c = self.subspace_pcas_[cls]
                rec = pca_c.inverse_transform(pca_c.transform(X_scaled_chunk))
                errs[:, j] = np.linalg.norm(X_scaled_chunk - rec, axis=1)
            inv_err = 1.0 / (errs + 1e-6)
            return inv_err / inv_err.sum(axis=1, keepdims=True)

        if self.method == "centroid":
            centroid_matrix = np.vstack([self.centroids_[c] for c in self.classes_])
            if self.metric == "cosine":
                sims = Z_chunk @ centroid_matrix.T
                dists = np.maximum(1.0 - sims, 1e-4)
            else:
                dists = np.linalg.norm(Z_chunk[:, None, :] - centroid_matrix[None, :, :], axis=2)
            inv_dists = 1.0 / (dists + 1e-6)
            return inv_dists / inv_dists.sum(axis=1, keepdims=True)

        # Distance-weighted k-NN di ruang PCA
        k = min(self.n_neighbors, len(self.y_train_))
        if self.metric == "cosine":
            sims = Z_chunk @ self.X_pca_train_.T
            top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
            top_sims = np.take_along_axis(sims, top_idx, axis=1)
            dists = np.maximum(1.0 - top_sims, 1e-4)
        else:
            z_sq = np.sum(Z_chunk ** 2, axis=1, keepdims=True)
            tr_sq = np.sum(self.X_pca_train_ ** 2, axis=1)[None, :]
            sq_dists = np.maximum(z_sq + tr_sq - 2.0 * (Z_chunk @ self.X_pca_train_.T), 0.0)
            top_idx = np.argpartition(sq_dists, k - 1, axis=1)[:, :k]
            dists = np.sqrt(np.take_along_axis(sq_dists, top_idx, axis=1)) + 1e-4

        top_labels = self.y_train_[top_idx]
        weights = 1.0 / dists

        for j, cls in enumerate(self.classes_):
            cw = self.class_weights_.get(cls, 1.0)
            probs[:, j] = (weights * (top_labels == cls)).sum(axis=1) * cw

        row_sums = probs.sum(axis=1, keepdims=True)
        return np.divide(
            probs,
            row_sums,
            out=np.full_like(probs, 1.0 / n_classes),
            where=row_sums > 0,
        )

    def predict_proba(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Menghitung skor probabilitas untuk setiap kelas di self.classes_."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        X_scaled = self._standardize(X)
        Z_raw = self._pca_raw_project(X_scaled)
        Z = self._project_subspace(Z_raw)

        if len(Z) <= batch_size:
            return self._predict_proba_chunk(Z, X_scaled if self.method == "subspace" else None)

        chunks = []
        for start in range(0, len(Z), batch_size):
            end = start + batch_size
            x_chunk = X_scaled[start:end] if self.method == "subspace" else None
            chunks.append(self._predict_proba_chunk(Z[start:end], x_chunk))
        return np.vstack(chunks)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Memprediksi label kelas ekspresi wajah."""
        probs = self.predict_proba(X)
        best_indices = np.argmax(probs, axis=1)
        return np.array([self.classes_[idx] for idx in best_indices])

    def predict_one(self, feature_vector: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Memprediksi 1 sampel wajah -> (label, confidence, dict_skor)."""
        probs = self.predict_proba(feature_vector.reshape(1, -1))[0]
        best_idx = int(np.argmax(probs))
        label = self.classes_[best_idx]
        confidence = float(probs[best_idx])
        score_map = {cls: float(probs[i]) for i, cls in enumerate(self.classes_)}
        return label, confidence, score_map

    def predict_one_detailed(
        self, feature_vector: np.ndarray
    ) -> Tuple[str, float, Dict[str, float], List[float]]:
        """Memprediksi 1 sampel dan mengembalikan koordinat (PC1, PC2) di ruang PCA."""
        X = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
        X_scaled = self._standardize(X)
        Z_raw = self._pca_raw_project(X_scaled)
        pca_2d = (
            [float(Z_raw[0, 0]), float(Z_raw[0, 1])]
            if Z_raw.shape[1] >= 2
            else [float(Z_raw[0, 0]), 0.0]
        )

        Z = self._project_subspace(Z_raw)
        probs = self._predict_proba_chunk(Z, X_scaled if self.method == "subspace" else None)[0]
        best_idx = int(np.argmax(probs))
        label = self.classes_[best_idx]
        confidence = float(probs[best_idx])
        score_map = {cls: float(probs[i]) for i, cls in enumerate(self.classes_)}
        return label, confidence, score_map, pca_2d
