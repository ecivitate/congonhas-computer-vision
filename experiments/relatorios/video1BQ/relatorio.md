# Ocupação das vagas: video1BQ

- Vídeo: `video1BQ.mp4`
- Trecho: 08:26 a 20:16 do relógio da live, 11,8 h, 4.262 amostras, uma a cada 10 s
- Hora do relógio: leitura do OCR do dataset (data/metadata/images_v1.csv)
- Alinhamento com a referência: dx = 2,5 px, dy = -70,0 px (confiança 0,17)
- Filtros: mediana de 50 s; chegada confirmada após 180 s ocupada, saída após 120 s vazia

## Resumo

75 chegadas e 74 saídas; 81 aviões ocuparam as vagas (contando os que já estavam lá no início e os que continuavam no fim). Em média havia 6,1 aviões parados ao mesmo tempo, no máximo 8. A GOL somou mais horas paradas: 35,1 de 72,7 horas-avião (48%). A vaga mais ocupada foi a V5 (90% do tempo).

## Por vaga

| Vaga | Ocupada | % do tempo | GOL | LATAM | AZUL | Aviões | Permanência média | Maior permanência | Encoberta |
|---|---|---|---|---|---|---|---|---|---|
| V1 | 5,6 h | 47% | 5,5 h | 0,0 h | 0,1 h | 6 | 56 min | 1 h 22 min | 1,2 h |
| V2 | 9,2 h | 77% | 7,6 h | 1,6 h | 0,0 h | 9 | 1 h 05 min | 2 h 02 min | 0,0 h |
| V3 | 8,3 h | 70% | 5,1 h | 2,1 h | 1,1 h | 8 | 1 h 02 min | 1 h 28 min | 0,0 h |
| V4 | 8,8 h | 75% | 1,5 h | 6,3 h | 1,0 h | 9 | 1 h 11 min | 1 h 56 min | 0,0 h |
| V5 | 10,7 h | 90% | 1,5 h | 8,5 h | 0,6 h | 12 | 59 min | 3 h 01 min | 0,0 h |
| V6* | 10,2 h | 86% | 6,2 h | 4,0 h | 0,0 h | 11 | 1 h 01 min | 2 h 05 min | 0,0 h |
| V7* | 9,3 h | 79% | 4,7 h | 4,0 h | 0,6 h | 12 | 48 min | 2 h 56 min | 0,0 h |
| V8* | 10,6 h | 89% | 3,0 h | 7,6 h | 0,0 h | 14 | 47 min | 1 h 53 min | 0,0 h |

\* vaga do fundo, menos confiável (ver as notas no fim).

## Por companhia

| Companhia | Horas-avião paradas | Só V1–V5 | Aviões | Chegadas | Saídas | Permanência média | Média ao mesmo tempo | Máximo ao mesmo tempo |
|---|---|---|---|---|---|---|---|---|
| GOL | 35,1 h | 21,2 h | 38 | 37 | 35 | 57 min | 3,0 | 5 |
| LATAM | 34,1 h | 18,5 h | 36 | 31 | 32 | 1 h 06 min | 2,9 | 5 |
| AZUL | 3,5 h | 2,8 h | 7 | 7 | 7 | 30 min | 0,3 | 1 |
| Outra | 0,0 h | 0,0 h | 0 | 0 | 0 | — | 0,0 | 0 |

## Aviões parados em cada hora (média)

| Hora | GOL | LATAM | AZUL | Total |
|---|---|---|---|---|
| 08:00 (34 min) | 1,7 | 4,1 | 0,0 | 5,8 |
| 09:00 | 3,5 | 3,3 | 0,2 | 7,0 |
| 10:00 | 3,7 | 1,3 | 0,4 | 5,4 |
| 11:00 | 2,6 | 4,1 | 0,0 | 6,7 |
| 12:00 | 1,7 | 4,8 | 0,0 | 6,5 |
| 13:00 | 2,0 | 3,3 | 0,9 | 6,1 |
| 14:00 | 3,5 | 1,5 | 0,4 | 5,3 |
| 15:00 | 3,7 | 2,6 | 0,4 | 6,7 |
| 16:00 | 3,9 | 2,2 | 0,9 | 7,0 |
| 17:00 | 2,5 | 3,7 | 0,2 | 6,5 |
| 18:00 | 2,5 | 2,5 | 0,0 | 5,1 |
| 19:00 | 3,5 | 1,8 | 0,1 | 5,4 |
| 20:00 (17 min) | 3,3 | 3,2 | 0,0 | 6,5 |

## Aviões, um por linha

| Vaga | Companhia | Chegada | Saída | Permanência |
|---|---|---|---|---|
| V2 | GOL | antes do início | 09:51 | pelo menos 1 h 25 min |
| V4 | LATAM | antes do início | 08:49 | pelo menos 23 min |
| V5 | LATAM | antes do início | 09:07 | pelo menos 41 min |
| V6 | LATAM | antes do início | 09:22 | pelo menos 56 min |
| V7 | LATAM | antes do início | 09:21 | pelo menos 55 min |
| V8 | LATAM | antes do início | 08:36 | pelo menos 10 min |
| V3 | GOL | 08:35 | 10:03 | 1 h 28 min |
| V8 | LATAM | 08:57 | 10:03 | 1 h 06 min |
| V1 | GOL | 09:07 | 10:19 | 1 h 11 min |
| V4 | LATAM | 09:13 | 10:12 | 58 min |
| V5 | LATAM | 09:21 | 10:30 | 1 h 09 min |
| V7 | GOL | 09:21 | 09:30 | 9 min |
| V6 | GOL | 09:22 | 11:26 | 2 h 05 min |
| V7 | AZUL | 09:43 | 09:49 | 6 min |
| V7 | AZUL | 09:51 | 10:24 | 33 min |
| V8 | GOL | 10:03 | 11:01 | 58 min |
| V3 | GOL | 10:09 | 11:18 | 1 h 09 min |
| V2 | GOL | 10:31 | 11:33 | 1 h 02 min |
| V4 | LATAM | 10:37 | 11:49 | 1 h 12 min |
| V5 | LATAM | 10:52 | 13:47 | 2 h 55 min |
| V1 | GOL | 10:54 | 11:42 | 48 min |
| V8 | LATAM | 11:01 | 11:20 | 19 min |
| V7 | LATAM | 11:12 | 14:08 | 2 h 56 min |
| V3 | GOL | 11:26 | 12:31 | 1 h 06 min |
| V6 | LATAM | 11:26 | 12:07 | 40 min |
| V8 | LATAM | 11:32 | 13:24 | 1 h 53 min |
| V4 | LATAM | 11:53 | 12:49 | 57 min |
| V2 | GOL | 11:59 | 13:02 | 1 h 03 min |
| V6 | LATAM | 12:09 | 13:11 | 1 h 02 min |
| V3 | GOL | 12:49 | 14:12 | 1 h 23 min |
| V4 | AZUL | 13:05 | 14:05 | 1 h 00 min |
| V8 | GOL | 13:24 | 13:34 | 10 min |
| V1 | GOL | 13:26 | 14:16 | 51 min |
| V6 | LATAM | 13:27 | 14:10 | 43 min |
| V8 | LATAM | 13:40 | 14:07 | 27 min |
| V5 | GOL | 13:47 | 14:27 | 40 min |
| V8 | GOL | 14:07 | 14:56 | 49 min |
| V2 | GOL | 14:11 | 15:17 | 1 h 06 min |
| V6 | LATAM | 14:16 | 14:48 | 32 min |
| V7 | GOL | 14:26 | 15:17 | 51 min |
| V1 | GOL | 14:37 | 15:55 | 1 h 19 min |
| V4 | LATAM | 14:41 | 15:29 | 47 min |
| V5 | AZUL | 14:44 | 15:22 | 38 min |
| V3 | LATAM | 14:47 | 15:48 | 1 h 00 min |
| V6 | GOL | 15:17 | 16:39 | 1 h 22 min |
| V8 | LATAM | 15:17 | 16:07 | 49 min |
| V5 | LATAM | 15:22 | 18:23 | 3 h 01 min |
| V2 | GOL | 15:25 | 16:24 | 58 min |
| V7 | GOL | 15:29 | 17:12 | 1 h 42 min |
| V4 | GOL | 15:35 | 17:04 | 1 h 30 min |
| V3 | AZUL | 16:07 | 17:05 | 58 min |
| V8 | LATAM | 16:18 | 17:05 | 46 min |
| V1 | GOL | 16:22 | 17:44 | 1 h 22 min |
| V2 | LATAM | 16:35 | 17:52 | 1 h 17 min |
| V6 | GOL | 16:47 | 18:19 | 1 h 31 min |
| V3 | AZUL | 17:08 | 17:16 | 9 min |
| V8 | LATAM | 17:08 | 18:32 | 1 h 24 min |
| V4 | LATAM | 17:09 | 19:05 | 1 h 56 min |
| V7 | GOL | 17:29 | 18:32 | 1 h 03 min |
| V2 | LATAM | 17:58 | 18:06 | 8 min |
| V2 | GOL | 18:06 | 20:08 | 2 h 02 min |
| V5 | GOL | 18:23 | 18:32 | 9 min |
| V8 | GOL | 18:32 | 18:39 | 7 min |
| V5 | GOL | 18:35 | 18:46 | 11 min |
| V8 | LATAM | 18:41 | 19:20 | 40 min |
| V7 | GOL | 18:41 | 18:53 | 11 min |
| V6 | GOL | 18:51 | 19:10 | 20 min |
| V7 | LATAM | 18:53 | 19:01 | 8 min |
| V5 | LATAM | 18:53 | 18:57 | 4 min |
| V5 | GOL | 19:04 | 19:29 | 25 min |
| V3 | LATAM | 19:12 | depois do fim | pelo menos 1 h 04 min |
| V6 | GOL | 19:13 | 20:08 | 55 min |
| V8 | GOL | 19:20 | depois do fim | pelo menos 56 min |
| V7 | GOL | 19:27 | 19:44 | 17 min |
| V5 | LATAM | 19:29 | 20:11 | 42 min |
| V1 | AZUL | 19:38 | 19:44 | 6 min |
| V7 | GOL | 19:48 | depois do fim | pelo menos 28 min |
| V6 | LATAM | 20:08 | depois do fim | pelo menos 9 min |
| V2 | LATAM | 20:08 | depois do fim | pelo menos 9 min |
| V4 | LATAM | 20:09 | depois do fim | pelo menos 8 min |
| V5 | GOL | 20:11 | depois do fim | pelo menos 5 min |

## Como ler

- As horas vêm do estado filtrado de cada vaga: cada amostra ocupada vale 10 s. Horas-avião somam as vagas (2 aviões parados por 1 h = 2 horas-avião).
- A permanência média só usa os aviões que chegaram e saíram dentro do trecho.
- V6–V8 são as vagas do fundo: no teste, a acurácia delas foi de 0,50 a 0,85, contra 0,98 a 0,99 em V1–V5. A coluna "Só V1–V5" é a mais confiável.
- À noite a detecção piora e não há gabarito para medir o erro; leia as horas da noite com cuidado.
- "Encoberta" é o tempo em que um overlay da live (o banner sobre a V1) escondia a vaga; nesse tempo a vaga mantém o estado anterior.
