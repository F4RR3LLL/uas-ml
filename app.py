import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

st.set_page_config(page_title="Clustering Bunga Iris", page_icon="🌸", layout="wide")
st.markdown(
    """
    <style>
    .hero {padding:1.2rem 1.5rem;border-radius:14px;background:linear-gradient(135deg,#3b1f5f,#8b3a8b);color:white;margin-bottom:1rem;}
    .hero h1 {margin:0;font-size:1.7rem;color:white;} .hero p {margin:.3rem 0 0;opacity:.85;}
    </style>
    <div class="hero"><h1>🌸 Clustering Bunga Iris</h1>
    <p>Pengelompokan berdasarkan ukuran sepal dan petal dengan K-Means, Agglomerative, DBSCAN, dan GMM</p></div>
    """,
    unsafe_allow_html=True,
)

FITUR = ["Panjang sepal (cm)", "Lebar sepal (cm)", "Panjang petal (cm)", "Lebar petal (cm)"]


@st.cache_data
def muat_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FITUR)
    df["Spesies"] = [iris.target_names[i] for i in iris.target]
    return df, iris.target
3

df, y_asli = muat_data()
X = df[FITUR].values
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)
pca = PCA(n_components=2, random_state=42).fit(Xs)
Z = pca.transform(Xs)


def jalankan(algo, k, eps, min_samples):
    if algo == "K-Means":
        m = KMeans(n_clusters=k, n_init=10, random_state=42)
    elif algo == "Agglomerative (Ward)":
        m = AgglomerativeClustering(n_clusters=k, linkage="ward")
    elif algo == "DBSCAN":
        m = DBSCAN(eps=eps, min_samples=min_samples)
    else:
        m = GaussianMixture(n_components=k, random_state=42)
    return m.fit_predict(Xs), m


def metrik(label):
    ada = set(label) - {-1}
    if len(ada) < 2:
        return None
    mask = label != -1
    return {
        "Silhouette": silhouette_score(Xs[mask], label[mask]),
        "Davies-Bouldin": davies_bouldin_score(Xs[mask], label[mask]),
        "ARI (vs spesies)": adjusted_rand_score(y_asli, label),
    }


tab1, tab2, tab3 = st.tabs(["Eksplorasi Klaster", "Prediksi Bunga Baru", "Tentang"])

with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        algo = st.selectbox("Algoritma", ["K-Means", "Agglomerative (Ward)", "DBSCAN", "Gaussian Mixture"])
        k = st.slider("Jumlah klaster (k)", 2, 8, 3, disabled=(algo == "DBSCAN"))
        eps, ms = 0.6, 5
        if algo == "DBSCAN":
            eps = st.slider("eps", 0.2, 1.5, 0.6, 0.05)
            ms = st.slider("min_samples", 2, 10, 5)
        label, _ = jalankan(algo, k, eps, ms)
        hasil = metrik(label)
        if hasil is None:
            st.warning("Hanya terbentuk satu klaster. Ubah parameter.")
        else:
            st.metric("Silhouette (makin tinggi makin baik)", f"{hasil['Silhouette']:.3f}")
            st.metric("Davies-Bouldin (makin rendah makin baik)", f"{hasil['Davies-Bouldin']:.3f}")
            st.metric("Adjusted Rand Index vs spesies asli", f"{hasil['ARI (vs spesies)']:.3f}")
        if algo == "DBSCAN":
            st.caption(f"Titik noise: {(label == -1).sum()}")
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        ax[0].scatter(Z[:, 0], Z[:, 1], c=label, cmap="tab10", s=28)
        ax[0].set_title(f"Hasil {algo}")
        for i, sp in enumerate(sorted(df["Spesies"].unique())):
            ax[1].scatter(Z[df["Spesies"] == sp, 0], Z[df["Spesies"] == sp, 1], s=28, label=sp)
        ax[1].set_title("Spesies asli (pembanding)")
        ax[1].legend(fontsize=7)
        for a in ax:
            a.set_xlabel("PC1"); a.set_ylabel("PC2")
        st.pyplot(fig)

    st.subheader("Memilih jumlah klaster untuk K-Means")
    ks = range(2, 9)
    inersia, sil = [], []
    for kk in ks:
        km = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(Xs)
        inersia.append(km.inertia_)
        sil.append(silhouette_score(Xs, km.labels_))
    fig2, ax2 = plt.subplots(1, 2, figsize=(9, 3))
    ax2[0].plot(list(ks), inersia, marker="o"); ax2[0].set_title("Elbow (inersia)")
    ax2[1].plot(list(ks), sil, marker="o", color="tab:red"); ax2[1].set_title("Silhouette")
    for a in ax2:
        a.set_xlabel("k")
    st.pyplot(fig2)

with tab2:
    st.write("Masukkan ukuran bunga, lalu lihat masuk klaster mana (K-Means, k = 3).")
    a, b, c, d = st.columns(4)
    sl = a.number_input(FITUR[0], 4.0, 8.0, 5.8, 0.1)
    sw = b.number_input(FITUR[1], 2.0, 4.5, 3.0, 0.1)
    pl = c.number_input(FITUR[2], 1.0, 7.0, 4.3, 0.1)
    pw = d.number_input(FITUR[3], 0.1, 2.6, 1.3, 0.1)
    km3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Xs)
    if st.button("Tentukan klaster", type="primary"):
        baru = scaler.transform([[sl, sw, pl, pw]])
        klaster = int(km3.predict(baru)[0])
        jarak = np.linalg.norm(km3.cluster_centers_ - baru, axis=1)
        st.success(f"Bunga ini masuk **Klaster {klaster}** (jarak ke pusat: {jarak[klaster]:.2f}).")
        fig3, ax3 = plt.subplots(figsize=(5, 3.8))
        ax3.scatter(Z[:, 0], Z[:, 1], c=km3.labels_, cmap="tab10", s=24, alpha=.6)
        zb = pca.transform(baru)
        ax3.scatter(zb[:, 0], zb[:, 1], c="black", marker="*", s=250, label="Bunga baru")
        ax3.legend(); ax3.set_xlabel("PC1"); ax3.set_ylabel("PC2")
        st.pyplot(fig3)
        # catatan: nomor klaster K-Means bersifat acak, bukan nama spesies
        st.caption("Nomor klaster hanya label kelompok, bukan nama spesies.")

with tab3:
    st.markdown(
        """
        **Data:** Iris (150 bunga, 4 fitur ukuran). Fitur distandarisasi dengan *StandardScaler* sebelum di-cluster.

        **Algoritma:** K-Means, Agglomerative (Ward), DBSCAN, dan Gaussian Mixture.

        **Evaluasi:** Silhouette dan Davies-Bouldin menilai kualitas klaster tanpa label, sedangkan
        Adjusted Rand Index membandingkan klaster dengan spesies asli sebagai pembanding saja.

        Visualisasi memakai PCA 2 komponen, sehingga jarak pada grafik hanya perkiraan dari 4 dimensi.
        """
    )
