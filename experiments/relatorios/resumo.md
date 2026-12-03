# Ocupação prevista nos vídeos processados

Gerado por `python descrever_video.py --todos`. Cada vídeo tem o relatório completo na sua pasta.

## Horas-avião paradas por companhia

Todas as vagas; entre parênteses, só V1–V5, as vagas mais confiáveis.

| Vídeo | Trecho | GOL | LATAM | AZUL | Outra | Total |
|---|---|---|---|---|---|---|
| [30-07-26](30-07-26/relatorio.md) | 12:24 a 00:01 (11,6 h) | 34,5 (24,6) | 31,0 (15,5) | 5,6 (4,4) | 0,0 (0,0) | 71,1 (44,5) |
| [14-08-26](14-08-26/relatorio.md) | 12:28 a 00:01 (11,6 h) | 27,6 (15,7) | 29,1 (18,3) | 5,6 (4,5) | 1,4 (1,4) | 63,7 (39,9) |
| [15-08-26](15-08-26/relatorio.md) | 12:24 a 00:01 (11,6 h) | 29,0 (20,2) | 28,4 (16,7) | 3,5 (1,4) | 2,3 (0,2) | 63,2 (38,5) |
| [video1BQ](video1BQ/relatorio.md) | 08:26 a 20:16 (11,8 h) | 35,1 (21,2) | 34,1 (18,5) | 3,5 (2,8) | 0,0 (0,0) | 72,7 (42,6) |

## Fração do tempo em que cada vaga ficou ocupada

| Vídeo | V1 | V2 | V3 | V4 | V5 | V6* | V7* | V8* |
|---|---|---|---|---|---|---|---|---|
| 30-07-26 | 87% | 76% | 63% | 81% | 76% | 67% | 75% | 87% |
| 14-08-26 | 67% | 88% | 62% | 79% | 49% | 50% | 69% | 87% |
| 15-08-26 | 86% | 54% | 74% | 59% | 59% | 46% | 77% | 89% |
| video1BQ | 47% | 77% | 70% | 75% | 90% | 86% | 79% | 89% |

\* vagas do fundo, menos confiáveis (acurácia de 0,50 a 0,85 no teste).
Os vídeos incluem a noite, quando a detecção piora e não há gabarito.
