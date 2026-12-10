| Method | Rank-1 | AUC | TAR@1e-3 (own thr) | TAR@1e-4 (own thr) | TAR (LFW-clean thr 1e-3) | FMR (LFW-clean thr 1e-3) | FMR (LFW-clean thr 1e-4) |
|---|---|---|---|---|---|---|---|
| none | 43.0% | 0.8893 | 25.8% | 16.3% | 78.5% | 1.61e-01 | 6.04e-02 |
| classical | 42.8% | 0.8886 | 25.3% | 16.0% | 78.3% | 1.62e-01 | 6.14e-02 |
| gfpgan | 16.3% | 0.7658 | 15.3% | 10.8% | 44.7% | 8.09e-02 | 1.46e-02 |
| cf_w0.5 | 19.1% | 0.7667 | 7.0% | 5.6% | 65.4% | 2.60e-01 | 1.19e-01 |
| cf_w1 | 21.1% | 0.7781 | 7.3% | 5.7% | 66.7% | 2.60e-01 | 1.18e-01 |
| student | 27.8% | 0.8210 | 23.4% | 17.9% | 89.1% | 5.61e-01 | 2.89e-01 |
TinyFace, 1000 identities (1 probe + 1 gallery photo each), 999000 impostor pairs. Every method is applied to both sides. LFW-clean thresholds: ArcFace {0.001: 0.20337672531604767, 0.0001: 0.28278589248657227}, student {0.001: 0.261575311422348, 0.0001: 0.34259146451950073}.
