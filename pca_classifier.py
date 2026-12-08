"""Klasifikasi ekspresi wajah berbasis PCA (Principal Component Analysis).

Alur klasifikasi:
1. Standardisasi vektor fitur HOG menggunakan StandardScaler.
2. Proyeksi fitur ke ruang komponen utama (subspace) menggunakan PCA.
3. Normalisasi subspace ekspresi:
   - Melewati skip_top_pcs komponen awal (pencahayaan global & latar) jika dikonfigurasi.
   - Pembobotan eigenvalue power-whitening (lambda ** -whiten_power) agar komponen
     ekspresi mikro (alis/mulut) tidak tenggelam oleh variasi identitas global.
4. Klasifikasi di ruang PCA:
   - method='knn'      : Distance-weighted k-NN (cosine/euclidean) di ruang PCA.
   - method='centroid' : Nearest Centroid (jarak/kemiripan terdekat ke centroid kelas).
   - method='subspace' : Class-specific PCA reconstruction error minimum.
"""

from typing import Dict, List, Tuple, Union

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize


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

        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.skip_pcs_: int = 0
        self.pc_scale_: np.ndarray | None = None
        self.classes_: List[str] = []
        self.X_pca_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.centroids_: Dict[str, np.ndarray] = {}
        self.class_weights_: Dict[str, float] = {}
        self.subspace_pcas_: Dict[str, PCA] = {}

    def _project_subspace(self, Z_raw: np.ndarray) -> np.ndarray:
        """Menerapkan skip_top_pcs, power-whitening, dan normalisasi L2 pada vektor PCA."""
        Z_sub = Z_raw[:, self.skip_pcs_ :]
        if self.pc_scale_ is not None:
            Z_sub = Z_sub * self.pc_scale_
        Z_sub = Z_sub.astype(np.float32)
        if self.metric == "cosine":
            Z_sub = normalize(Z_sub, axis=1).astype(np.float32)
        return Z_sub

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PCAClassifier":
        """Melatih StandardScaler, PCA, dan membangun indeks subspace kelas."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        X_scaled = self.scaler.fit_transform(X)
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
                c_vec = normalize(c_vec, axis=1)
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

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Memproyeksikan fitur HOG ke ruang PCA yang telah dinormalisasi."""
        if self.pca is None:
            raise RuntimeError("Model belum dilatih. Panggil fit() terlebih dahulu.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        Z_raw = self.pca.transform(X_scaled).astype(np.float32)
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
        if self.pca is None:
            raise RuntimeError("Model belum dilatih. Panggil fit() terlebih dahulu.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        X_scaled = self.scaler.transform(X)
        Z_raw = self.pca.transform(X_scaled).astype(np.float32)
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
        X_scaled = self.scaler.transform(X)
        Z_raw = self.pca.transform(X_scaled).astype(np.float32)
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
