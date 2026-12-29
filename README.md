# NBA Shot Quality Model

> 🇺🇸 [Read in English](README.en.md) · Esta é a versão em português.

Um modelo de gradient boosting que prevê a probabilidade de um arremesso da NBA ser convertido, usando características espaciais e do contexto do jogo extraídas da NBA Stats API.

## Visão geral

Modelos de qualidade de arremesso vão além do aproveitamento bruto (FG%): estimam a probabilidade *esperada* de cada tentativa com base em onde e como ela foi feita. Este modelo treina com três temporadas de dados arremesso a arremesso (~600 mil tentativas) e devolve uma probabilidade calibrada de acerto para cada arremesso.

**Variável alvo:** `SHOT_MADE_FLAG` (1 = acertou, 0 = errou)

## Variáveis usadas

| Variável | Origem | Descrição |
|---|---|---|
| `SHOT_DISTANCE` | NBA API | Distância até a cesta (pés) |
| `SHOT_ANGLE` | Calculada | Ângulo em relação à frente da cesta, via `atan2(LOC_X, LOC_Y)` |
| `LOC_X`, `LOC_Y` | NBA API | Coordenadas na quadra (décimos de pé) |
| `PERIOD` | NBA API | Período do jogo (1–4, prorrogação = 5+) |
| `SECONDS_ELAPSED` | Calculada | Segundos decorridos no período atual |
| `IS_CLUTCH` | Calculada | Últimos 2 min do 4º quarto / prorrogação |
| `IS_3PT` | Calculada | Indicador de tentativa de três pontos |
| `ACTION_TYPE` | NBA API | Tipo de arremesso (Jump Shot, Layup etc.) |
| `SHOT_TYPE` | NBA API | 2 pontos ou 3 pontos |
| `SHOT_ZONE_*` | NBA API | Zona básica, área e faixa |

## Tecnologias

| Biblioteca | Papel |
|---|---|
| `nba_api` | Coleta dos dados arremesso a arremesso |
| `pandas` / `numpy` | Manipulação dos dados e cálculo das variáveis |
| `xgboost` | Classificador gradient boosting |
| `optuna` | Ajuste de hiperparâmetros (50 tentativas, validação cruzada de 5 partes) |
| `scikit-learn` | Pipelines, métricas, calibração |
| `shap` | Explicabilidade do modelo (valores SHAP) |
| `matplotlib` / `seaborn` | Gráficos estáticos |
| `plotly` | Gráficos interativos |
| `imbalanced-learn` | Utilitários para classes desbalanceadas |
| `joblib` | Persistência do modelo |

## Estrutura do projeto

```
ShotQualityModel/
├── main.py                      # Ponto de entrada: roda o pipeline completo
├── config.py                    # Temporadas, caminhos, listas de variáveis
├── requirements.txt
├── data/
│   ├── raw/                     # Cache em Parquet por temporada (criado automaticamente)
│   └── processed/
├── models/
│   └── shot_quality_xgb.joblib  # Modelo treinado
├── outputs/plots/               # Todos os gráficos gerados
└── src/
    ├── data_collection.py       # Coleta via nba_api com cache em Parquet
    ├── feature_engineering.py   # Ângulo, contexto de tempo, codificação de categorias
    ├── model.py                 # XGBoost + ajuste com Optuna
    ├── evaluate.py              # Métricas, ROC, calibração, SHAP
    └── visualize.py             # Mapas de arremessos e mapas de calor
```

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

```bash
python main.py
```

A primeira execução busca os dados de arremessos na NBA API (~30 chamadas por temporada) e guarda o resultado em arquivos Parquet. As execuções seguintes leem do cache na hora.

**Configurar as temporadas**: edite o `config.py`:

```python
SEASONS = ["2023-24", "2022-23", "2021-22"]
```

## Saídas

Depois de uma execução completa, os arquivos abaixo ficam em `outputs/plots/`:

| Arquivo | Descrição |
|---|---|
| `shot_chart.png` | Dispersão na meia quadra (verde = acerto, vermelho = erro) |
| `shot_quality_heatmap.png` | Mapa hexagonal do FG% previsto por zona da quadra |
| `feature_importance.png` | Ranking das variáveis por ganho no XGBoost |
| `roc_curve.png` | Curva ROC no conjunto de teste separado |
| `calibration.png` | Probabilidade prevista vs. FG% real |
| `shap_summary.png` | Valores SHAP: impacto de cada variável nas previsões |

## Desempenho do modelo

Avaliado em um conjunto de teste estratificado de 20% (121.677 arremessos, de um total de 608.382 em 3 temporadas):

| Métrica | Valor |
|---|---|
| AUC-ROC | 0,6655 |
| Log Loss | 0,6344 |
| Brier Score | 0,2231 |
| Acurácia | 0,63 |

> Um AUC-ROC de ~0,67 é coerente com a literatura de qualidade de arremesso: a maior parte do resultado de um arremesso se explica pela habilidade de quem arremessa e pelo acaso, não só pelo contexto. O modelo identifica corretamente as zonas de alta probabilidade (garrafão, três pontos do canto) em contraste com as de baixa (meia distância longa), com probabilidades bem calibradas.

## Fonte dos dados

Os dados de arremessos vêm da [NBA Stats API](https://www.nba.com/stats) pela biblioteca Python `nba_api`. Não é preciso chave de API. Os dados cobrem jogos da temporada regular das temporadas configuradas.

> **Observação:** a distância do defensor mais próximo e os dados de relógio de posse ao vivo dependem do endpoint de rastreamento (`PlayerDashPtShots`), que devolve estatísticas agregadas por jogador e zona, não por arremesso. Essas variáveis podem entrar no pipeline quando houver uma fonte de rastreamento por arremesso.
