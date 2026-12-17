# HydroWatch Surabaya

Aplikasi web (Streamlit) untuk melihat **kecenderungan hujan 1 jam ke depan** di Kota Surabaya dan
**indikator risiko genangan/banjir** sederhana.

## Fitur
- **Prediksi hujan**: model AI (LSTM) membaca data cuaca 24 jam terakhir dari Open-Meteo dan memperkirakan hujan 1 jam ke depan.
- **Indikator risiko banjir**: aturan sederhana yang menggabungkan jumlah hujan dan ketinggian lokasi (DEM Copernicus GLO-90 via Open-Meteo).
- **Cuaca wilayah lain**: data cuaca per jam untuk kota/kabupaten lain di Indonesia (tanpa AI).

## Keterbatasan
- Perkiraan hujan bersifat kecenderungan; model cenderung meremehkan hujan deras/lebat dan bisa terlambat menangkap awal hujan.
- Berlaku untuk satu titik perwakilan Kota Surabaya.
- Indikator banjir belum dicocokkan dengan catatan kejadian banjir; tidak memperhitungkan drainase, pasang surut, dan tutupan lahan.
- Bukan layanan resmi. Untuk peringatan dini, ikuti BMKG dan BPBD.

## Menjalankan secara lokal (disarankan Python 3.12)
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Data cuaca: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
