# Progress & Catatan Arsitektur — MTA Subway Big Data (Kelompok Smile · TK47G06)

Dokumen hidup (*single source of truth*) yang merangkum seluruh progress pengerjaan, keputusan arsitektur/infrastruktur, status ML, dan bahan presentasi PPT.

> **Terakhir diperbarui:** 12 Desember 2026  
> **Branch aktif:** `feat/dashboard-gtfs-cluster-peak` (pushed ke `origin` pada commit `005eba6`)

---

## 1. Status Progress Keseluruhan

### Selesai
- [x] **Fase 1 — Batch ELT Pipeline (`96a3c76`, Firdaus Arif R):**
  - Jalur `NY Open Data SODA API → MinIO (Bronze → Silver → Gold, Parquet) → PostgreSQL` dengan DuckDB.
  - Mekanisme *incremental fingerprint check* harian (`ingest_day`) & 12 aturan kualitas data (`Pass 1` cek *blocking*, `Pass 2` tulis Silver & Gold).
  - CronJob Kubernetes harian `mta-batch-elt` (`01:00 UTC`).
- [x] **Fase 2 — Dashboard Awal & Training Mingguan (`b3a9001`, `a92b633`, Firdaus Arif R):**
  - Aplikasi Streamlit terhubung ke PostgreSQL (akun read-only `mta_grafana`) dengan dukungan pilih sumber (`public`, `etl`, `elt`).
  - CronJob Kubernetes mingguan `mta-train` (`Senin 03:00 UTC`, `--days 365`).
- [x] **Fase 3 — Ekspansi Fitur Analitik & Redesign Dashboard (`c8b8e5a`, `005eba6`, Bil):**
  - Jembatan GTFS `public.dim_gtfs_stop` (496 `stop_id` dari NY Open Data `5f5g-n3cz`) untuk menggabungkan keterlambatan real-time GTFS-RT dengan data ridership per kompleks stasiun.
  - Klastering stasiun `K-Means (k = 3)` (`public.mart_station_cluster`) & ambang jam padat P80 per stasiun.
  - Perombakan total UI dashboard (`pipeline/app/streamlit_app.py`, `pipeline/app/smooth_charts.py`, `pipeline/app/nyc_boroughs.geojson`, `pipeline/.streamlit/config.toml`):
    - Tema putih bersih, nol emoji, navigasi pill aktif (mengatasi bug lebar 700px Plotly di tab tersembunyi).
    - Peta siluet khusus 5 borough NYC (tanpa peta dunia), daftar ranking **Vercel Soft-Bar**, kontrol **Pill Chips + Popover** satu klik, kartu kawasan hybrid (**Mini Sparkline + 24h Equalizer**), 5 grafik **SVG spline interaktif** halus, dan **Scatter skala log** pada analisis kepadatan vs keterlambatan.
  - Perbaikan deploy Kubernetes: `pipeline/k8s/deploy.sh` kini memaketkan seluruh folder `app/` ke ConfigMap `mta-app-code`, `pipeline/k8s/app.yaml` membawa flag tema putih, dan `train.py` mendukung `holdout_days` adaptif untuk tes lokal.

### Sedang Berjalan / Pending
- [ ] **Akses Server Klaster i-SMILE:** minta `kubeconfig` (akses namespace `mta-pipeline` + port-forward MinIO/DB) & akses *Collaborator* di repo utama `fxrdhan/mta-subway-bigdata`.
- [ ] **Upgrade ML Pipeline & MLOps Gate** *(detail lengkap di `pipeline/ML_UPGRADE_CONTEXT.md`)*:
  - Hilangkan *target leakage* `profile_mean` + validasi kronologis.
  - Tambah profil per hari `(station, dow, hour)`, fitur `borough`, `cluster_id`, `is_bridge_day`, dan `categorical_features`.
  - Evaluasi & perbaiki anomali 6 stasiun di K-Means + simpan Silhouette Score `k = 2..5`.
  - Tambah **Champion–Challenger Gate** di `train.py` + seksi **Riwayat 5 Model ML** di tab `Status Sistem`.
  - Optimasi memori (`float32`/`category`) untuk uji training penuh hingga ~701 hari (~2 tahun) di server lab.
- [ ] **Merge & Deploy ke Server Lab i-SMILE:** buka PR ke `fxrdhan/mta-subway-bigdata` → jalankan `sh pipeline/k8s/deploy.sh` → picu 1× run `mta-batch-elt` & `mta-train` pada data penuh (365/701 hari) → catat metrik produksi final di bagian 3 dokumen ini.
- [ ] **Update `pipeline/README.md` & Susun Slide PPT Presentasi.**

---

## 2. Arsitektur Sistem & Infrastruktur (Bahan PPT)

### Dua Jalur Data (Lambda-style)
1. **Jalur Batch ELT (Ridership Historis — MTA SODA API, ~701 hari / Jan 2025 – Des 2026):**
   - **Extract (`ingest.py`):** tiap pagi `01:00 UTC` (08:00 WIB) cek "sidik jari" harian (`count`, `sum(ridership)`, `sum(transfers)`, `max(updated_at)`) dibandingkan dengan tabel `ingest_day`. Jika `0 changed` → langsung selesai tanpa unduh apa-apa. Jika ada hari baru/revisi → hanya unduh hari yang berubah ke **Bronze**.
   - **Transform (`transform.py`, DuckDB di atas Parquet MinIO):**
     - **Pass 1 (Quality Gate):** periksa 12 aturan kualitas di seluruh bulan yang berubah sebelum menulis apa pun. Pelanggaran *blocking* langsung menghentikan job (`QualityError`) sehingga Silver/Gold/dashboard tetap memakai data valid terakhir.
     - **Pass 2 (Clean & Aggregate):** perbaiki anomali non-blocking (`negative_transfers`, `station_mode_mismatch`), tandai `dst_transition_hour`, tulis file bulanan ke **Silver**, lalu bangun tabel ringkasan **Gold** (harian, per jam, fare class, profil jam stasiun, `dim_station`, `dim_date`).
   - **Load (`load.py`):** ganti bulan terdampak di PostgreSQL dalam 1 transaksi atomik + refresh jembatan `dim_gtfs_stop`. Dashboard membaca dari PostgreSQL (cache `ttl=600` detik / 10 menit).
2. **Jalur Streaming (Keterlambatan Kereta — GTFS-Realtime):**
   - Mengalir real-time per menit melalui **Kafka + Spark Streaming** (`tugas_minggu11/streaming/`) menuju tabel `gtfs_delay_minute` dan `gtfs_delay_hourly` di PostgreSQL.
   - Digabungkan dengan data ridership menggunakan jembatan `public.dim_gtfs_stop` (`stop_id ↔ station_complex_id`).

### Pembagian 3 Pod Kubernetes di Klaster Lab i-SMILE
| Workload | File Manifest | Jadwal | Limit Resource | Fungsi |
|---|---|---|---|---|
| **Web Dashboard (`mta-app`)** | `pipeline/k8s/app.yaml` | Selalu aktif (Deployment) | 1 CPU · **1 GiB RAM** | Melayani UI Streamlit (read-only PostgreSQL, bukan untuk training), dipublikasikan lewat Cloudflare Tunnel + Access |
| **Batch ELT (`mta-batch-elt`)** | `pipeline/k8s/batch-elt.yaml` | Harian `01:00 UTC` | 2 CPU · **2,5 GiB RAM** | Cek sidik jari MTA, transformasi DuckDB Bronze→Silver→Gold, load PostgreSQL |
| **ML Training (`mta-train`)** | `pipeline/k8s/train.yaml` | Mingguan `Senin 03:00 UTC` | 4 CPU · **6 GiB RAM** | Melatih K-Means & HistGradientBoosting dari Parquet Silver MinIO (script Python murni, bukan Jupyter Notebook; `workload: jupyter` hanya label node fisik ber-RAM besar) |

*Catatan operasi:* belum ada CI/CD otomatis (`.github/workflows` kosong); pembaruan klaster dilakukan manual via `sh pipeline/k8s/deploy.sh`. Monitoring infrastruktur menggunakan Prometheus + Grafana (`mta_grafana`); log pod `mta-train` hanya bertahan 7 hari / 2 run, sedangkan riwayat 5 versi model + metrik tersimpan di `public.ml_model`.

---

## 3. Model Machine Learning & Metrik Evaluasi

### Dua Model Utama (+ 1 Ambang Statistik)
1. **K-Means Clustering (`k = 3`, Unsupervised):** mengelompokkan 428 stasiun berdasarkan 48 fitur proporsi penumpang per jam (24 jam hari kerja + 24 jam akhir pekan) ke **Kawasan Perkantoran**, **Pusat Transit**, dan **Kawasan Permukiman**.
2. **HistGradientBoostingRegressor (`loss="poisson"`, Supervised):** memprediksi jumlah penumpang per jam per stasiun. Dipilih karena cepat untuk jutaan baris di CPU klaster tanpa dependency berat (`lightgbm`/`xgboost`), native handle `NaN`, dan loss Poisson cocok untuk *count data* non-negatif yang miring (*right-skewed*).
3. **Deteksi Jam Padat:** aturan ambang persentil ke-80 (**P80**) per stasiun (20% jam terpadat stasiun tersebut), dievaluasi dengan skor `peak_f1`.

### Catatan Metrik
- **Baseline Lokal (Data Uji 5 Hari: 28 Nov – 2 Des 2026, 4 hari train / 1 hari holdout):**
  - Regresi: `MAE = 36,94` vs `Baseline Profile MAE = 42,35` (~12,8% lebih akurat dari rata-rata profil; rata-rata volume = `336,5`/jam → error relatif ~11%), `R² = 0,9789`, `Peak F1 = 0,9174`.
  - K-Means Silhouette Score: `k=2: 0,4144` · **`k=3: 0,4350`** (sebaran `285 / 137 / 6` — 6 stasiun anomali perlu dicek) · `k=4: 0,2835` · `k=5: 0,2885`.
- **Produksi Penuh di Server Lab (365 / 701 Hari — DIISI SETELAH RUN DI SERVER):**
  - `MAE`: *(pending)* · `Baseline MAE`: *(pending)* · `WMAPE`: *(pending)* · `RMSE`: *(pending)* · `R²`: *(pending)*
  - `Peak Precision / Recall / F1`: *(pending)*
  - `K-Means Silhouette (k=2..5)`: *(pending)*

---

## 4. Ringkasan 6 Tab Dashboard (Bahan Demo Presentasi)

1. **Ringkasan:** Cockpit 3 kolom — KPI utama & Donut Tap OMNY, Peta Siluet khusus 5 borough NYC (toggle Kepadatan / Tipe Kawasan + filter borough pill), kurva spline harian, dan daftar **12 Stasiun Tersibuk (Vercel Soft-Bar)** dengan sorot stasiun di peta.
2. **Kawasan & Stasiun:** 3 kartu hybrid (**Mini Sparkline + 24h Equalizer**), kurva perbandingan ritme hari kerja 3 kawasan, dan inspektor 1 stasiun (*Hari Kerja vs Akhir Pekan* + *Tren Harian Stasiun*).
3. **Pola Jam:** 2 kartu split (*Jam Tersibuk* vs *Jam Terlengang*), kurva *Hari Kerja vs Akhir Pekan*, *Porsi 4 Zona Waktu*, *Beda Hari Kerja vs Akhir Pekan*, dan matriks Hari × Jam.
4. **Keterlambatan:** Filter pill rentang waktu & jalur, Ring *Tepat Waktu*, kurva tren arah Utara vs Selatan (satuan menit + batas 5 mnt), ranking jalur & 10 stasiun paling terlambat, serta **Scatter Skala Log** (*Apakah Stasiun Ramai Lebih Sering Telat?*).
5. **Prediksi:** Popover cari stasiun & tanggal + slider jam → **Speedometer Gauge** (*Jam Padat* vs *Normal*), ringkasan rentang jam padat hari itu, dan kurva perkiraan 24 jam dengan *Zona Padat* terarsir.
6. **Status Sistem:** Status run terakhir, waktu update, kualitas data, riwayat `pipeline_run`, dan temuan `quality_month` *(akan ditambah riwayat 5 model `ml_model`)*.

---

## 5. Antisipasi Pertanyaan Dosen (Q&A Cepat)

- **Kenapa job batch jalan tiap hari padahal data MTA tidak selalu rilis tiap hari?**  
  Karena pakai *incremental fingerprint check* — tiap pagi cuma cek ringkasan 1 detik; jika `0 changed` langsung berhenti tanpa unduh/olah ulang, tapi begitu MTA rilis atau merevisi data lama, dashboard otomatis terbarui maksimal dalam 24 jam.
- **Bagaimana menjamin dashboard tidak rusak kalau data MTA kotor?**  
  Menerapkan validasi 2-pass di DuckDB: Pass 1 mengecek 12 aturan kualitas di seluruh bulan terdampak sebelum menulis apa pun; pelanggaran *blocking* membatalkan run sehingga Silver/Gold/PostgreSQL tetap menampilkan data valid terakhir.
- **Kenapa `HistGradientBoosting (loss="poisson")` bukan Deep Learning / Random Forest?**  
  Data tabular 3,75–7,2 juta baris di pod CPU (`6 GiB` RAM, tanpa GPU). `HistGradientBoosting` cepat (berbasis histogram seperti LightGBM), ringan tanpa dependency tambahan, dan `loss="poisson"` sesuai untuk data hitungan non-negatif berdistribusi miring.
- **Kenapa pakai 365 hari vs ~701 hari (2 tahun)?**  
  365 hari hemat RAM dan menangkap 1 siklus musim, namun tiap bulan/libur cuma muncul 1×. Dengan optimasi tipe data (`float32`/`category`), seluruh ~701 hari (2 siklus musim & hari libur penuh) bisa dilatih nyaman di dalam batas 6 GiB RAM.
- **Apa pengaman kalau hasil retraining hari Senin lebih buruk dari minggu lalu?**  
  Versi awal langsung menimpa `is_current = true` (namun menyimpan 5 versi untuk rollback manual). Peningkatan selanjutnya menambahkan **Champion–Challenger Gate** otomatis + panel riwayat skor model di tab `Status Sistem`.

---

## 6. Catatan Awal Pembangunan Infrastruktur & ETL/ELT *(Diisi oleh Arif)*

Bagian ini disiapkan untuk merangkum riwayat pembangunan infrastruktur awal (Minggu 9–11) sebagai bahan presentasi PPT dan dokumentasi tim:

- **Setup Klaster & Jaringan i-SMILE:** *(node, namespace `db`/`s3`/`mta-pipeline`, Cloudflare Tunnel & Access, alasan pemilihan arsitektur)*
- **Setup Storage & Warehouse:** *(MinIO bucket `mta`, PostgreSQL + skema `public`/`etl`/`elt`, role `mta` & `mta_grafana`)*
- **Perjalanan ETL Minggu 10 → ELT Minggu 11 → Batch Harian:** *(kendala awal, alasan pindah ke DuckDB & incremental fingerprint, serta setup Kafka + Spark Streaming GTFS-RT)*
- **Monitoring & Operasi Server:** *(setup Prometheus/Grafana, cara cek log/job, dan rencana akses tim / CI-CD)*

