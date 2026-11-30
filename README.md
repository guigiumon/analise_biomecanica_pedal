# Análise Biomecânica de Altura do Selim com YOLO11s-Pose

Pipeline automatizado em Python para estimar a extensão máxima do joelho durante ciclos de pedalada a partir de vídeos e classificar a altura do selim (**baixo**, **ideal** ou **alto**), com rastreamento secundário da perna oposta/quadril para correção angular baseada na projeção geométrica entre os quadris.

## Visão Geral

O sistema utiliza detecção de *keypoints* humanos via **YOLO11s-Pose** (`ultralytics`) para acompanhar a articulação **quadril–joelho–tornozelo** ao longo do vídeo:

1. **Seleção do sujeito principal:** foca automaticamente na pessoa com maior área de detecção no quadro.
2. **Análise principal e rastreamento secundário:** calcula o ângulo interno do joelho na perna principal (configurável via `lado`, com padrão `"direito"`), mantendo o rastreamento da perna oposta e do quadril esquerdo com limiar de confiança mais permissivo para medir a distância aparente entre os quadris (`dist_quadris_px`) e a razão `razao_quadril_coxa = dist_quadris_px / comp_coxa_px`.
3. **Correção angular por inclinação/perspectiva:** quando `razao_quadril_coxa` supera o limiar de referência `r_ref`, aplica um ajuste proporcional controlado por `ganho_graus` e limitado por `max_correcao_graus`.
4. **Segmentação de ciclos e diagnóstico:** suaviza a série temporal do ângulo, identifica vales de maior flexão com `scipy.signal.find_peaks`, extrai a extensão máxima por ciclo e classifica cada ciclo segundo a faixa de referência:
   * **Baixo:** `< 140°`
   * **Ideal:** `140° – 150°`
   * **Alto:** `> 150°`
5. **Consolidação e visualização:** exporta CSVs com o detalhamento por ciclo e o veredito consolidado por vídeo, além de salvar imagens de diagnóstico (frames de maior flexão/extensão e gráficos de extensão máxima por ciclo).

## Estrutura do Projeto

```text
pdi_projeto_final/
├── projeto_final.py       # Pipeline principal de detecção, correção, ciclos, CSVs e gráficos
├── yolo11s-pose.pt        # Pesos do modelo YOLO11s-Pose (baixado automaticamente se ausente)
├── videos/                # Pasta de entrada com os vídeos (.mp4, .avi, .mov, .mkv)
├── imagens_saida/         # Imagens geradas (extremos_<video>.png e <video>_extensao_ciclos.png)
├── analise_ciclos.csv     # Métricas e diagnóstico ciclo a ciclo
├── veredito_videos.csv    # Resumo e veredito consolidado por vídeo
├── .gitignore
└── README.md
```
## Configuração de ambiente
  -Criação de ambiente virtual e download de dependencias:
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install ultralytics opencv-python numpy pandas scipy matplotlib

## Execução:
  - ativação do ambiente virtual e exercução do programa:
    source .venv/bin/activate
    python projeto_final.py
