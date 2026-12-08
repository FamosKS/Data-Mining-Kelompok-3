"""Praktikum Data Mining 14 — interpretasi model peringatan dini kelulusan.

Latihan terbimbing 4.1–4.6 dan Tugas 1–5.
Python 3.10+. Instal: python -m pip install numpy pandas matplotlib scikit-learn
Jalankan: python praktikum_data_mining_14.py
Offline: python praktikum_data_mining_14.py --data student-mat.csv
Telaah setelah bertukar ringkasan: python praktikum_data_mining_14.py --telaah
Tugas 3 dan 5 menggunakan contoh studi kasus modul. Telaah contoh berjalan otomatis.
Hanya berkas .py yang perlu diunggah. Hasil dibuat lokal di folder hasil_14.
Sumber studi kasus: Student Performance (Cortez & Silva), skenario B modul UNP.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

SUMBER = ("https://raw.githubusercontent.com/guipsamora/pandas_exercises/master/"
          "04_Apply/Students_Alcohol_Consumption/student-mat.csv")


def uji_model(sumber):
    siswa = pd.read_csv(sumber, sep=None, engine="python")
    target = (siswa["G3"] < 10).astype(int)
    fitur = siswa.drop(columns=["G1", "G2", "G3", "absences"]).assign(G1=siswa["G1"])
    kategori = fitur.select_dtypes(exclude="number").columns.tolist()
    angka = [nama for nama in fitur if nama not in kategori]
    latih, uji = train_test_split(siswa.index, test_size=0.25, stratify=target,
                                  random_state=42)
    proses = ColumnTransformer([
        ("num", "passthrough", angka),
        ("kat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), kategori),
    ])
    pohon = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42)
    model = make_pipeline(proses, pohon)
    model.fit(fitur.loc[latih], target.loc[latih])
    data = pd.DataFrame({
        "aktual": target.loc[uji].to_numpy(),
        "prediksi": model.predict(fitur.loc[uji]),
        "skor": model.predict_proba(fitur.loc[uji])[:, 1],
    })
    data["tingkat"] = pd.cut(data.skor, [-0.01, 0.5, 0.85, 1.0],
                             labels=["Rendah", "Sedang", "Tinggi"])
    return data, model, fitur.loc[uji]


def tabel_risiko(data):
    tabel = data.groupby("tingkat", observed=True).aktual.agg(
        siswa="size", tidak_lulus="sum", proporsi="mean").iloc[::-1]
    tabel["proporsi"] = tabel.proporsi.map("{:.0%}".format)
    tindakan = {"Tinggi": "Pendampingan BK dan komunikasi dengan orang tua",
                "Sedang": "Wali kelas memantau nilai periode berikutnya",
                "Rendah": "Layanan rutin"}
    tabel["tindakan"] = tabel.index.map(tindakan)
    print("Skor unik:", np.unique(data.skor.round(3)))
    print(tabel.to_string())


def jelaskan_siswa(data, model, fitur_uji):
    proses, pohon = model.steps[0][1], model.steps[1][1]
    fitur = proses.transform(fitur_uji)
    siswa = fitur[0:1]
    daun = pohon.apply(fitur)
    nama = proses.get_feature_names_out()
    istilah = {"G1": "nilai periode pertama", "age": "usia"}
    print("Jalur keputusan untuk siswa pertama pada data uji:")
    for node in pohon.decision_path(siswa).indices:
        if node == daun[0]:
            break
        kolom = pohon.tree_.feature[node]
        nilai, batas = siswa[0, kolom], pohon.tree_.threshold[node]
        ciri = nama[kolom].split("__", 1)[-1]
        tanda = "≤" if nilai <= batas else ">"
        print(f"  {istilah.get(ciri, ciri)} = {nilai:g} ({tanda} {batas:g})")
    sejalur = data.loc[daun == daun[0]]
    hasil = "tidak lulus" if data.aktual.iloc[0] else "lulus"
    print(f"Siswa ini berada pada tingkat risiko {data.tingkat.iloc[0]}. "
          f"Dari {len(sejalur)} siswa uji dengan jalur yang sama, "
          f"{sejalur.aktual.sum()} akhirnya tidak lulus. Siswa ini sendiri {hasil}.")


def bootstrap(aktual, prediksi):
    """Ambil ulang pasangan label-prediksi, dengan pengembalian."""
    rng = np.random.default_rng(42)
    hasil = []
    for _ in range(2000):
        indeks = rng.integers(0, len(aktual), len(aktual))
        y, p = aktual[indeks], prediksi[indeks]
        if y.sum() and p.sum():
            tepat = ((y == 1) & (p == 1)).sum()
            hasil.append((tepat / y.sum(), tepat / p.sum()))
    if not hasil:
        raise ValueError("Recall atau presisi tidak terdefinisi pada sampel bootstrap.")
    return np.percentile(hasil, [2.5, 97.5], axis=0).T


def grafik(data, folder):
    # Siswa dengan skor sama diperlakukan sebagai satu kelompok.
    kelompok = data.groupby("skor").aktual.agg(["size", "sum"]).sort_index(ascending=False)
    x = np.r_[0, kelompok["size"].cumsum()]
    y = np.r_[0, kelompok["sum"].cumsum()]
    print(pd.DataFrame({"Didampingi": x, "Terjangkau": y}).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, "o-", label="Prioritas berdasarkan skor")
    ax.plot([0, x[-1]], [0, y[-1]], "--", color="gray", label="Pemilihan acak (rata-rata)")
    ax.set(xlabel="Jumlah siswa yang didampingi", ylabel="Siswa tidak lulus yang terjangkau",
           title="Berapa siswa berisiko yang terjangkau pada tiap kapasitas?", xlim=(0, None),
           ylim=(0, None))
    for batas, label, offset in [(.85, "Risiko tinggi", (8, -28)),
                                  (.50, "Tinggi + sedang", (8, -32))]:
        grup = data[data.skor > batas]
        jumlah, terjangkau = len(grup), int(grup.aktual.sum())
        ax.annotate(f"{label}\n{jumlah} tempat, {terjangkau} kasus",
                    (jumlah, terjangkau), xytext=offset, textcoords="offset points",
                    fontsize=9, arrowprops={"arrowstyle": "-", "color": "gray"})
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "3_kurva_gain.png", dpi=150)
    plt.close(fig)

    # Rekonstruksi contoh draf. Kedua panel menggunakan angka uji yang sama.
    # Baseline menebak semua siswa lulus. Recall baseline selalu nol.
    akurasi = (data.aktual == data.prediksi).mean()
    baseline = (data.aktual == 0).mean()
    recall = data.loc[data.aktual == 1, "prediksi"].mean()
    fig, (lama, baru) = plt.subplots(1, 2, figsize=(10, 4.6))
    nama = ["Semua lulus", "Pohon keputusan"]
    lama.bar(nama, [baseline, akurasi], color="gray")
    lama.set(ylim=(max(0, min(baseline, akurasi) - .04), 1), title="Contoh sebelum perbaikan",
             ylabel="Akurasi (sumbu dipotong)")
    posisi = np.arange(2)
    for offset, nilai, label in [(-.18, [baseline, akurasi], "Akurasi"),
                                 (.18, [0, recall], "Proporsi kasus terjangkau")]:
        batang = baru.bar(posisi + offset, nilai, .36, label=label)
        baru.bar_label(batang, labels=[f"{v:.0%}" for v in nilai], padding=2)
    baru.set(xticks=posisi, xticklabels=nama, ylim=(0, 1.13),
             title="Pohon keputusan menjangkau siswa berisiko")
    baru.legend(loc="upper center", bbox_to_anchor=(.5, -.10), frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "3_grafik_sebelum_sesudah.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def simpan_ringkasan(bagian, folder):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.085, .925, "Pendampingan setelah nilai periode pertama",
             fontsize=17, weight="bold")
    fig.text(.085, .89, "Ringkasan untuk kepala sekolah dan guru BK", fontsize=12)
    posisi = .82
    for judul, isi in bagian:
        fig.text(.085, posisi, judul, fontsize=12, weight="bold")
        baris = textwrap.wrap(isi, width=79)
        for teks in baris:
            posisi -= .025
            fig.text(.085, posisi, teks, fontsize=10.5)
        posisi -= .052
    fig.savefig(folder / "4_ringkasan_satu_halaman.pdf")
    plt.close(fig)


def contoh_telaah(data, tinggi, prioritas, folder):
    """Contoh telaah simulasi berdasarkan butir hasil dan rekomendasi pada Bagian 6."""
    total_kasus = int(data.aktual.sum())
    kasus_tinggi = int(tinggi.aktual.sum())
    tambahan = int(prioritas.aktual.sum()) - kasus_tinggi
    ringkasan = (
        f"Guru BK dapat memakai nilai periode pertama untuk memprioritaskan pendampingan. "
        f"Pada data uji berisi {len(data)} siswa, mendampingi {len(tinggi)} siswa dengan "
        f"skor tinggi menjangkau {kasus_tinggi} dari {total_kasus} siswa yang akhirnya "
        f"tidak lulus. Kami menyarankan sekolah memperluas pendampingan ke tingkat sedang "
        f"bila sumber daya mencukupi."
    )
    telaah_contoh = {
        "status": "Simulasi berdasarkan studi kasus modul Pertemuan 14",
        "ringkasan_yang_ditelaah": ringkasan,
        "hal_yang_jelas": (
            f"Pengguna dan hasilnya jelas. Guru BK mengetahui bahwa {len(tinggi)} tempat "
            f"pendampingan menjangkau {kasus_tinggi} dari {total_kasus} kasus pada data uji."
        ),
        "hal_yang_membingungkan": (
            f"Frasa ‘bila sumber daya mencukupi’ tidak menyebut kapasitas tambahan. "
            f"Tambahkan bahwa pemantauan {len(prioritas) - len(tinggi)} siswa tingkat sedang "
            f"akan menjangkau {tambahan} kasus tambahan pada data uji."
        ),
        "pertanyaan_pengambil_keputusan": (
            f"Jika guru BK hanya mampu mendampingi {len(tinggi)} siswa, siapa yang akan "
            f"memantau siswa tingkat sedang dan kapan mereka perlu dirujuk ke guru BK?"
        ),
    }
    teks = json.dumps(telaah_contoh, indent=2, ensure_ascii=False)
    (folder / "5_contoh_telaah_sejawat.json").write_text(teks, encoding="utf-8")
    print("\nTUGAS 5 — Contoh telaah sejawat (simulasi)", teks, sep="\n")


def telaah(folder):
    print("Baca ringkasan kelompok lain. Gunakan daftar periksa bagian 6 modul.")
    pertanyaan = {
        "kelompok_yang_ditelaah": "Nama kelompok yang ringkasannya kamu baca",
        "judul": "Judul ringkasan kelompok tersebut",
        "sudah_jelas": "Satu bagian yang jelas dan bukti spesifik dari ringkasan",
        "membingungkan": "Satu bagian yang membingungkan dan usulan perbaikan",
        "pertanyaan": "Satu pertanyaan pengambil keputusan terkait bukti, kapasitas, atau risiko",
    }
    jawaban = {}
    for kunci, petunjuk in pertanyaan.items():
        while not (isi := input(petunjuk + ": ").strip()):
            print("Isi berdasarkan ringkasan yang benar-benar ditelaah.")
        jawaban[kunci] = isi
    (folder / "5_telaah_sejawat.json").write_text(
        json.dumps(jawaban, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=SUMBER, help="CSV Student Performance matematika")
    parser.add_argument("--hasil", type=Path, default=Path("hasil_14"))
    parser.add_argument("--telaah", action="store_true", help="Isi telaah nyata tugas 5")
    args = parser.parse_args()
    folder = args.hasil
    folder.mkdir(exist_ok=True, parents=True)
    if args.telaah:
        telaah(folder)
        return

    data, model, fitur_uji = uji_model(args.data)
    aktual, prediksi = data.aktual.to_numpy(), data.prediksi.to_numpy()
    tn, fp, fn, tp = confusion_matrix(aktual, prediksi, labels=[0, 1]).ravel()
    gagal, ditandai = tp + fn, tp + fp
    if not gagal or not ditandai:
        raise ValueError("Data uji memerlukan kasus positif dan prediksi positif.")
    alami = [
        f"Dari {len(data)} siswa uji, {gagal} akhirnya tidak lulus matematika.",
        f"Model menandai {ditandai} siswa untuk pendampingan.",
        f"Dari {gagal} siswa yang tidak lulus, {tp} ditandai dan {fn} terlewat.",
        f"Dari {ditandai} siswa yang ditandai, {fp} ternyata lulus (alarm palsu).",
    ]
    (r0, r1), (p0, p1) = bootstrap(aktual, prediksi)
    interval = (f"Model menjangkau {tp/gagal:.1%} siswa yang tidak lulus "
                f"(IK bootstrap 95% {r0:.1%}–{r1:.1%}), dan {tp/ditandai:.1%} "
                f"siswa yang ditandai akhirnya tidak lulus (IK 95% {p0:.1%}–{p1:.1%}).")
    kecukupan = (f"Dengan {gagal} kasus tidak lulus, satu kasus mengubah recall "
                 f"sebesar {100/gagal:.1f} poin persentase. Rentang presisi selebar "
                 f"{100*(p1-p0):.1f} poin menunjukkan bahwa perkiraan beban alarm palsu "
                 "masih kasar. Data ini mendukung uji coba terbatas. Penerapan di sekolah "
                 "lain memerlukan validasi pada data sekolah tersebut.")
    tinggi = data[data.skor > .85]
    prioritas = data[data.skor > .5]
    pilihan = (f"Jika tersedia sekitar {len(tinggi)} tempat, prioritaskan skor tinggi "
               f"(di atas 0,85) untuk konseling BK. Pada data uji, pilihan ini menjangkau "
               f"{tinggi.aktual.sum()} dari {gagal} kasus. Dengan {len(prioritas)} tempat, "
               f"sertakan kelompok sedang (skor di atas 0,50 sampai 0,85) untuk pemantauan "
               f"wali kelas. Jangkauan naik menjadi {prioritas.aktual.sum()} dari {gagal} kasus.")
    bagian = [
        ("Kesimpulan", "Setelah nilai periode pertama tersedia, sekolah dapat memprioritaskan "
         "pendampingan matematika bagi siswa yang paling berisiko."),
        ("Bukti pada data uji", " ".join(alami) + " " + interval),
        ("Pilihan sesuai kapasitas", pilihan),
        ("Keputusan yang diminta", "Setujui uji coba satu semester, pilih kapasitas "
         "pendampingan dan tunjuk guru BK untuk mengevaluasi siswa terlewat serta alarm palsu."),
        ("Keterbatasan dan etika", "Data berasal dari Portugal. Validasi dengan data lokal "
         "sebelum penerapan. Skor digunakan untuk mengurutkan prioritas. Dampak konseling "
         "terhadap kelulusan belum diukur. Jaga kerahasiaan siswa dan gunakan hasil hanya "
         "untuk menawarkan bantuan."),
    ]
    print("4.1 — Membangun ulang Decision Tree skenario B")
    print(f"TP={tp} FN={fn} FP={fp} TN={tn}")
    print("4.2 / TUGAS 1 — Frekuensi alami", *alami, sep="\n")
    print("\n4.3 / TUGAS 2 — Ketidakpastian", interval, kecukupan, sep="\n")
    print("\n4.4 — Skor, tingkat risiko, proporsi aktual, dan tindakan")
    tabel_risiko(data)
    print("\n4.5 — Kurva gain dan kapasitas pendampingan")
    grafik(data, folder)
    print("\n4.6 — Menjelaskan satu prediksi")
    jelaskan_siswa(data, model, fitur_uji)
    simpan_ringkasan(bagian, folder)
    print(f"\nTugas 3 dan 4 tersimpan di {folder.resolve()}.")
    print("TUGAS 3 — Contoh grafik studi kasus modul", pilihan, sep="\n")
    print("Pada contoh draf, sumbu akurasi yang dipotong memperbesar kesan selisih. "
          "Grafik perbaikan dimulai dari nol dan menunjukkan berapa banyak kasus "
          "yang dijangkau dibandingkan dengan strategi memprediksi semua siswa lulus.")
    contoh_telaah(data, tinggi, prioritas, folder)


if __name__ == "__main__":
    main()
