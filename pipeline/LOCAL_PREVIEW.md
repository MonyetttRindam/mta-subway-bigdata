# Panduan Menjalankan Pratinjau Lokal Streamlit (untuk Agen Lokal / Windows)

Dokumen ini adalah arahan langsung untuk **agen Antigravity lokal** (atau pengguna di laptop Windows) agar dapat menyalakan dan memverifikasi **Dashboard Subway NYC (`pipeline/app/streamlit_app.py`)** secara interaktif di `http://localhost:8501`.

---

## 1. Konteks Perubahan pada Branch `feat/dashboard-gtfs-cluster-peak`

Perubahan terbaru di folder `pipeline/` mencakup:
1. **Jembatan GTFS (`dim_gtfs_stop`)**: [`schema.sql`](src/mta_pipeline/schema.sql), [`soda.py`](src/mta_pipeline/soda.py) (`fetch_gtfs_stops()` dari NY Open Data `5f5g-n3cz`, 496 `stop_id`), [`load.py`](src/mta_pipeline/load.py), dan [`__main__.py`](src/mta_pipeline/__main__.py).
2. **Klaster Stasiun K-Means (`k=3`) & Ambang Jam Padat P80**: [`train.py`](src/mta_pipeline/train.py) menghitung klaster stasiun + persentil ke-80 (`peak_threshold`) dan menyimpannya ke `mart_station_cluster` dan artefak `ml_model`.
3. **Upgrade Dashboard Streamlit**: [`app/streamlit_app.py`](app/streamlit_app.py) kini punya **6 tab**:
   - `Ringkasan`
   - `Stasiun` (baru: toggle peta **Klaster profil (K-Means)** + filter + ringkasan 3 klaster)
   - `Pola jam`
   - `Keterlambatan (Real-Time)` (baru: KPI keterlambatan, tren arah N/S, per rute, 15 stasiun paling terlambat via `dim_gtfs_stop`, dan scatter plot **Korelasi kepadatan penumpang vs keterlambatan**)
   - `Prediksi` (baru: status **Jam Padat vs Normal** + garis ambang P80 + label klaster)
   - `Pipeline`

---

## 2. Langkah Otomatis yang Harus Dijalankan Agen Lokal

Jalankan langkah berikut secara berurutan di folder repo (`mta-subway-bigdata`):

### Langkah 1 — Pastikan berada di branch & commit terbaru
```powershell
git fetch origin
git checkout feat/dashboard-gtfs-cluster-peak
git pull origin feat/dashboard-gtfs-cluster-peak
```

### Langkah 2 — Periksa tools yang tersedia di Windows
Cek apakah `uv`, `docker`, dan/atau `kubectl` sudah terpasang:
```powershell
uv --version
docker info
kubectl config current-context
```
- Jika **`uv` belum ada**, install dulu:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
  *(Pastikan `%USERPROFILE%\.local\bin` ada di `PATH` atau buka ulang shell.)*

---

### Langkah 3 — Siapkan PostgreSQL & Data (Pilih Jalur yang Tersedia)

#### Jalur A — Jika `kubectl` sudah terhubung ke klaster i-SMILE *(Prioritas jika tersedia & user punya password `mta_grafana`)*
1. Jalankan di background / terminal terpisah:
   ```powershell
   kubectl -n db port-forward svc/postgres 5432:5432
   ```
2. Langsung lanjut ke **Langkah 4** dengan `PGHOST=127.0.0.1`, `PGPORT=5432`, `PGDATABASE=mta`, `PGUSER=mta_grafana`, `PGPASSWORD=<password>`.

#### Jalur B — Jika Docker Desktop berjalan *(Paling cepat untuk pratinjau mandiri tanpa akses klaster)*
1. Jalankan container PostgreSQL 16 lokal pada port `15432`:
   ```powershell
   docker rm -f mta-local-pg 2>$null
   docker run -d --name mta-local-pg -e POSTGRES_USER=mta -e POSTGRES_PASSWORD=mta -e POSTGRES_DB=mta -p 15432:5432 postgres:16-alpine
   ```
   Tunggu sampai `docker exec mta-local-pg pg_isready -U mta -d mta` mengembalikan sukses.

2. Masuk ke folder `pipeline` dan set variabel lingkungan PowerShell:
   ```powershell
   cd pipeline
   $env:LAKE = "$env:TEMP\mta_preview_lake"
   $env:PGHOST = "127.0.0.1"
   $env:PGPORT = "15432"
   $env:PGDATABASE = "mta"
   $env:PGUSER = "mta"
   $env:PGPASSWORD = "mta"
   ```

3. Jalankan pipeline batch (ambil 5 hari terbaru asli dari MTA + 496 baris `dim_gtfs_stop`) dan latih model ML + klaster K-Means:
   ```powershell
   uv run --python 3.13 --extra ml python -m mta_pipeline --limit-days 5
   uv run --python 3.13 --extra ml python -m mta_pipeline.train --days 5
   ```
   *(Catatan: Jika ingin lebih cepat ~10 detik tanpa mengunduh 5 hari penuh dari SODA API, agen boleh mengisi data simulasi sintetis ke `public.*` dan `mart_station_cluster` menggunakan Python + `mta_pipeline.soda.fetch_gtfs_stops()`.)*

4. **Isi data contoh GTFS-RT di skema `elt`** agar tab **`Keterlambatan (Real-Time)`** dan **grafik korelasi** langsung menampilkan data:
   ```powershell
   uv run --python 3.13 --extra ml python -c "
   import datetime as dt, numpy as np, psycopg
   pg = psycopg.connect(autocommit=True)
   pg.execute('''
       CREATE SCHEMA IF NOT EXISTS elt;
       CREATE TABLE IF NOT EXISTS elt.gtfs_delay_minute (
           minute timestamptz NOT NULL, route_id text NOT NULL, direction text NOT NULL,
           observations integer NOT NULL, delay_observations integer NOT NULL,
           late_observations integer NOT NULL, sum_delay_s double precision NOT NULL,
           max_delay_s double precision, stopped_at integer NOT NULL,
           PRIMARY KEY (minute, route_id, direction)
       );
       CREATE TABLE IF NOT EXISTS elt.gtfs_delay_hourly (
           hour timestamptz NOT NULL, stop_id text NOT NULL, route_id text NOT NULL,
           observations integer NOT NULL, delay_observations integer NOT NULL,
           sum_delay_s double precision NOT NULL,
           PRIMARY KEY (hour, stop_id, route_id)
       );
   ''')
   rng = np.random.default_rng(42)
   base = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=6)
   stops = pg.execute('''
       SELECT m.stop_id, split_part(m.daytime_routes, ' ', 1) AS route_id
       FROM public.dim_gtfs_stop m
       JOIN public.dim_station s USING (station_complex_id)
       WHERE m.daytime_routes <> ''
       LIMIT 40
   ''').fetchall()
   routes = sorted({r for _, r in stops if r})
   with pg.transaction():
       for m in range(360):
           ts = base + dt.timedelta(minutes=m)
           wave = 35 * np.sin(m / 45.0)
           for i, r in enumerate(routes):
               for d in ('N', 'S'):
                   obs = int(rng.integers(10, 30)); d_obs = int(obs * 0.8)
                   avg_d = float(40 + (i % 5) * 22 + wave + (15 if d == 'S' else -10) + rng.normal(0, 18))
                   late = int(d_obs * np.clip((avg_d - 30) / 350.0, 0.02, 0.5))
                   pg.execute('INSERT INTO elt.gtfs_delay_minute VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                              (ts, r, d, obs, d_obs, late, avg_d * d_obs, max(avg_d + 140, 180), max(1, obs // 4)))
       for h in range(6):
           ts = base + dt.timedelta(hours=h)
           for i, (sid, r) in enumerate(stops):
               d_obs = int(rng.integers(15, 60))
               avg_d = float(35 + (i % 6) * 20 + rng.normal(0, 15))
               pg.execute('INSERT INTO elt.gtfs_delay_hourly VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                          (ts, sid, r, d_obs + 5, d_obs, avg_d * d_obs))
   print('GTFS-RT sample seeded:', len(routes), 'routes,', len(stops), 'stops')
   "
   ```

#### Jalur C — Jika Docker belum terinstall & tidak ada akses `kubectl`
Bantu pengguna menginstall Docker Desktop (`winget install Docker.DockerDesktop`) atau PostgreSQL lokal (`winget install PostgreSQL.PostgreSQL.16`), lalu ulangi Jalur B.

---

### Langkah 4 — Jalankan Streamlit & Buka di Browser Pengguna

Dari folder `pipeline/` dengan variabel `PG*` yang sudah di-set:
```powershell
uv run --python 3.13 --extra ml --extra app streamlit run app/streamlit_app.py --server.port=8501
```

Setelah server aktif di `http://localhost:8501`, beri tahu pengguna untuk membuka **`http://localhost:8501`** di browser dan memeriksa:
1. Tab **Stasiun** → ganti warna peta ke **`Klaster profil (K-Means)`**.
2. Tab **Keterlambatan (Real-Time)** → cek 4 KPI, tren, per rute, 15 stasiun paling terlambat, dan scatter plot korelasi.
3. Tab **Prediksi** → cek status **Jam Padat / Normal** dan garis ambang **P80**.

---

## 3. Catatan Penting Sebelum PR ke `fxrdhan/mta-subway-bigdata`

File `pipeline/LOCAL_PREVIEW.md` ini hanya untuk panduan pratinjau lokal. Jika pengguna nanti ingin membuat Pull Request bersih ke `fxrdhan/mta-subway-bigdata`, file ini boleh dipertahankan atau dihapus sesuai keinginan pengguna.
